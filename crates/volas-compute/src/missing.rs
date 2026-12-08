//! Missing values: what a non-finite input does to every kind of computation.
//!
//! NaN and both infinity signs are missing inputs. A missing value affects exactly
//! the outputs whose definition reads it, by one of three rules owned here:
//!
//! - **A per-row term** (a true range, a signed money flow, an up / down flag, a clamped
//!   difference, a rate of change, …) that reads a missing input is itself missing:
//!   [`term`] / [`terms`]. A comparison, `f64::max` / `f64::min` or a zero-base branch
//!   never steps over a missing input into an ordinary value.
//! - **A finite window** holding a missing row is missing: an output reduced from a
//!   window — a sum, an extremum, a position, a count — is NaN while the missing row is
//!   inside the window, and exactly what clean data gives once it has left. A running
//!   sum gets this from window locality ([`crate::guard`]) once its terms obey the term
//!   rule; a reduction that is not a sum (an extremum or its position, a tracker) is
//!   blanked by [`blank_windows`].
//! - **A recursive computation** (EMA cascade, Wilder smoothing, cumulative sums, the
//!   Hilbert transform, SAR, …) skips a row where any of its inputs is missing: the row
//!   outputs NaN, and the recursion continues from the last complete row as if the row
//!   did not exist — the computation runs, unchanged, on the complete rows only, and its
//!   outputs are scattered back to their original positions. A leading run of missing
//!   rows is the special case of a series that simply starts later.
//!
//! For recursions, [`CompleteRows`] owns the rule for a full computation and its
//! carried-state capture (which therefore describes the last complete row);
//! [`ResumeRows`] owns it for a resume over new rows, which reads only a bounded reach
//! of history. When no row is missing both hand the inputs through untouched. An
//! [`Input`] whose column already knows it holds no missing value (the frame remembers
//! that fact per column) is never scanned, so the common case costs nothing; otherwise
//! it costs one scan.

use std::borrow::Cow;
use volas_core::materialization::AdmittedWorkspace;

pub use volas_core::missing::{any_missing, is_missing};

mod pointwise;
pub(crate) use pointwise::{map_terms, repair_slots, Finiteness};

/// Whether every input has the same length — the shape a multi-input kernel that reads
/// its inputs unchecked requires; such a kernel gives an empty result otherwise.
#[inline]
pub(crate) fn same_len(inputs: &[&[f64]]) -> bool {
    inputs.windows(2).all(|w| w[0].len() == w[1].len())
}

/// Whether any of `reads` — the inputs one per-row term reads — is missing.
/// Branch-free, so a term's check compiles to a select.
#[inline(always)]
pub fn any_of(reads: &[f64]) -> bool {
    reads.iter().fold(false, |acc, &x| acc | is_missing(x))
}

/// The per-row term rule: `value`, the term computed from `reads`, unless one of those
/// inputs is missing — then the term is missing (NaN) whatever `value` came out as.
#[inline(always)]
pub fn term(reads: &[f64], value: f64) -> f64 {
    if any_of(reads) { f64::NAN } else { value }
}

// Scalar adapters keep cold admission's array materialization out of the caller.
// The missing rule itself remains solely in `term`.
#[cold]
#[inline(never)]
pub(crate) fn nonfinite_term2(a: f64, b: f64, value: f64) -> f64 {
    term(&[a, b], value)
}

#[cold]
#[inline(never)]
pub(crate) fn nonfinite_term3(a: f64, b: f64, c: f64, value: f64) -> f64 {
    term(&[a, b, c], value)
}

#[cold]
#[inline(never)]
pub(crate) fn nonfinite_term4(a: f64, b: f64, c: f64, d: f64, value: f64) -> f64 {
    term(&[a, b, c, d], value)
}

/// [`term`] for a term of several values (all missing together).
#[inline(always)]
pub fn terms<const K: usize>(reads: &[f64], values: [f64; K]) -> [f64; K] {
    if any_of(reads) { [f64::NAN; K] } else { values }
}

/// Whether any value of `window` is missing — the finite-window rule for one window.
#[inline]
pub fn holds_missing(window: &[f64]) -> bool {
    any_missing(window)
}

/// The finite-window rule over a whole series: set `out[i]` to NaN for every row `i`
/// whose window — the `span` rows of `x` ending at `i` — holds a missing value. For a
/// reduction that is not a running sum (an extremum, its position, a tracker's count):
/// its clean windows are already exact, and this leaves them alone. One scan when `x`
/// has a missing value, otherwise the scan that finds none.
#[inline(never)]
pub fn blank_windows(out: &mut [f64], x: &[f64], span: usize) {
    let n = out.len().min(x.len());
    if !any_missing(&x[..n]) {
        return;
    }
    blank_missing_windows(out, &x[..n], span);
}

#[cold]
#[inline(never)]
fn blank_missing_windows(out: &mut [f64], x: &[f64], span: usize) {
    blank_missing_slots(x, span, |i| out[i] = f64::NAN);
}

#[cold]
#[inline(never)]
fn blank_missing_slots(x: &[f64], span: usize, mut blank: impl FnMut(usize)) {
    let n = x.len();
    let first = x.iter().position(|&v| is_missing(v)).unwrap_or(n);
    let mut last = first;
    for (i, &value) in x.iter().enumerate().skip(first) {
        if is_missing(value) { last = i; }
        if i - last < span { blank(i); }
    }
}

/// Return an owned window result after applying the input rule. Keeping ownership
/// here also keeps repair's unwind cleanup outside the numerical kernel.
#[inline(never)]
pub(crate) fn blank_owned_windows(mut out: Vec<f64>, x: &[f64], span: usize) -> Vec<f64> {
    blank_windows(&mut out, x, span);
    out
}

/// Whether row `i` is complete: every input is present there.
#[inline]
fn complete(inputs: &[&[f64]], i: usize) -> bool {
    inputs.iter().all(|x| !is_missing(x[i]))
}

/// One input of a recursive computation: its values and, when its column already
/// knows it, whether any of them is missing. A known `false` skips every scan.
#[derive(Clone, Copy, Debug)]
pub struct Input<'a> {
    values: &'a [f64],
    has_missing: Option<bool>,
}

impl<'a> Input<'a> {
    /// Values with nothing known about them: scanned when it matters.
    pub fn new(values: &'a [f64]) -> Self {
        Input {
            values,
            has_missing: None,
        }
    }

    /// Values whose column knows whether any of them is missing.
    pub fn known(values: &'a [f64], has_missing: bool) -> Self {
        Input {
            values,
            has_missing: Some(has_missing),
        }
    }

    /// The values.
    pub fn values(&self) -> &'a [f64] {
        self.values
    }

    /// Whether any value in `[start..]` is missing: no scan for a known-complete input.
    fn any_missing_from(&self, start: usize) -> bool {
        self.has_missing != Some(false) && any_missing(&self.values[start..])
    }
}

fn values<'a>(inputs: &[Input<'a>]) -> Vec<&'a [f64]> {
    inputs.iter().map(|x| x.values).collect()
}

/// The rows every one of `inputs` has: their common length (`0` for none) — the
/// shortest's, should they differ, so no row is read past an input's end.
fn height(inputs: &[&[f64]]) -> usize {
    inputs.iter().map(|x| x.len()).min().unwrap_or(0)
}

/// The complete rows of a set of equal-length inputs.
#[derive(Clone, Debug, PartialEq)]
pub enum CompleteRows {
    /// Every row is complete: compute on the inputs as they are.
    All,
    /// Only the leading `start` rows are missing: compute on `inputs[start..]`.
    After(usize),
    /// Interior rows are missing: the original positions of the complete rows,
    /// ascending.
    Kept(Vec<usize>),
}

impl CompleteRows {
    /// Storage of the row map retained by a complete-row pass.
    pub fn allocated_bytes(&self) -> u128 {
        match self {
            Self::All | Self::After(_) => 0,
            Self::Kept(rows) => rows.capacity() as u128 * size_of::<usize>() as u128,
        }
    }

    /// Classify the rows of `inputs`: no scan at all when every input is known to be
    /// complete, else one pass over each input not known to be.
    pub fn of(inputs: &[Input]) -> CompleteRows {
        Self::classify(inputs, |range, inputs| {
            Ok::<_, std::convert::Infallible>(range.filter(|&row| {
                inputs.iter().all(|input| !is_missing(input.values[row]))
            }).collect())
        }).unwrap()
    }

    /// Classify and reserve the sparse row map within a directive's workspace.
    pub fn try_of(inputs: &[Input], workspace: AdmittedWorkspace) -> volas_core::Result<Self> {
        Self::classify(inputs, |range, inputs| {
            let keep = |&row: &usize| inputs.iter().all(|input| !is_missing(input.values[row]));
            let mut rows = workspace.alloc_vec(range.clone().filter(keep).count(), 0)?;
            rows.extend(range.filter(keep));
            Ok(rows)
        })
    }

    /// Number of positions in a sparse map. Complete inputs and leading
    /// warm-up rows are represented by borrowed slices and need no map.
    pub fn sparse_count(inputs: &[Input]) -> usize {
        Self::sparse_range(inputs).1.map_or(0, |range| {
            range.filter(|&row| inputs.iter().all(|input| !is_missing(input.values[row]))).count()
        })
    }

    fn sparse_range(inputs: &[Input]) -> (usize, Option<std::ops::Range<usize>>) {
        if inputs.iter().all(|x| x.has_missing == Some(false)) {
            return (0, None);
        }
        let n = inputs.iter().map(|input| input.values.len()).min().unwrap_or(0);
        let start = (0..n).find(|&i| inputs.iter().all(|input| !is_missing(input.values[i]))).unwrap_or(n);
        let sparse = inputs.iter().any(|x| x.any_missing_from(start));
        (start, sparse.then_some(start..n))
    }

    fn classify<E>(
        inputs: &[Input],
        kept: impl FnOnce(std::ops::Range<usize>, &[Input<'_>]) -> Result<Vec<usize>, E>,
    ) -> Result<Self, E> {
        match Self::sparse_range(inputs) {
            (_, Some(range)) => kept(range, inputs).map(Self::Kept),
            (0, None) => Ok(Self::All),
            (start, None) => Ok(Self::After(start)),
        }
    }

    /// `x` restricted to the complete rows (borrowed unless interior rows are dropped).
    pub fn gather<'a>(&self, x: &'a [f64]) -> Cow<'a, [f64]> {
        match self {
            CompleteRows::All => Cow::Borrowed(x),
            CompleteRows::After(start) => Cow::Borrowed(&x[*start..]),
            CompleteRows::Kept(rows) => Cow::Owned(rows.iter().map(|&i| x[i]).collect()),
        }
    }

    /// Borrow complete slices and gather sparse inputs into admitted storage.
    pub fn try_gather<'a>(&self, x: &'a [f64], workspace: AdmittedWorkspace) -> volas_core::Result<Cow<'a, [f64]>> {
        if let CompleteRows::Kept(rows) = self {
            let mut values = workspace.alloc_vec(rows.len(), rows.capacity() as u128 * size_of::<usize>() as u128)?;
            values.extend(rows.iter().map(|&i| x[i]));
            Ok(Cow::Owned(values))
        } else {
            Ok(self.gather(x))
        }
    }

    /// How many complete rows come before `row`.
    pub fn before(&self, row: usize) -> usize {
        match self {
            CompleteRows::All => row,
            CompleteRows::After(start) => row.saturating_sub(*start),
            CompleteRows::Kept(rows) => rows.partition_point(|&i| i < row),
        }
    }

    /// The original position of the `i`-th complete row.
    pub fn position(&self, i: usize) -> usize {
        match self {
            CompleteRows::All => i,
            CompleteRows::After(start) => start + i,
            CompleteRows::Kept(rows) => rows[i],
        }
    }

    /// Place `out`, computed over the complete rows, back at their original positions
    /// in a series of `n` rows; every missing row is NaN.
    pub fn scatter(&self, n: usize, out: Vec<f64>) -> Vec<f64> {
        match self {
            CompleteRows::All => out,
            CompleteRows::After(start) => {
                let mut full = Vec::with_capacity(n);
                full.resize(*start, f64::NAN);
                full.extend(out);
                full
            }
            CompleteRows::Kept(rows) => {
                let mut full = vec![f64::NAN; n];
                for (&i, v) in rows.iter().zip(out) {
                    full[i] = v;
                }
                full
            }
        }
    }

    /// Restore values in their existing buffer, allocating only the missing rows.
    pub fn try_scatter(&self, n: usize, mut out: Vec<f64>, workspace: AdmittedWorkspace) -> volas_core::Result<Vec<f64>> {
        let len = out.len();
        match self {
            CompleteRows::All => {}
            CompleteRows::After(start) => {
                workspace.reserve(&mut out, n.saturating_sub(len), 0)?;
                out.resize(n, f64::NAN);
                out.copy_within(..len, *start);
                out[..*start].fill(f64::NAN);
            }
            CompleteRows::Kept(rows) => {
                workspace.reserve(&mut out, n.saturating_sub(len), 0)?;
                out.resize(n, f64::NAN);
                let mut end = n;
                for (i, &row) in rows.iter().take(len).enumerate().rev() {
                    out[row + 1..end].fill(f64::NAN);
                    out[row] = out[i];
                    end = row;
                }
                out[..end].fill(f64::NAN);
            }
        }
        Ok(out)
    }
}

/// An output computed over the complete rows, placed back on every row (each missing
/// row NaN) — a series, a pair of series, or one that may be absent.
pub trait Scatter {
    /// `self`, computed over `rows` of a series of `n` rows, at their positions.
    fn scatter(self, rows: &CompleteRows, n: usize) -> Self;
}

impl Scatter for Vec<f64> {
    fn scatter(self, rows: &CompleteRows, n: usize) -> Self {
        rows.scatter(n, self)
    }
}

impl Scatter for (Vec<f64>, Vec<f64>) {
    fn scatter(self, rows: &CompleteRows, n: usize) -> Self {
        (rows.scatter(n, self.0), rows.scatter(n, self.1))
    }
}

impl<T: Scatter> Scatter for Option<T> {
    fn scatter(self, rows: &CompleteRows, n: usize) -> Self {
        self.map(|x| x.scatter(rows, n))
    }
}

/// `inputs` restricted to `rows`, borrowed unless interior rows are dropped.
fn gather<'a>(rows: &CompleteRows, inputs: &[&'a [f64]]) -> Vec<Cow<'a, [f64]>> {
    inputs.iter().map(|x| rows.gather(x)).collect()
}

fn views<'a>(gathered: &'a [Cow<[f64]>]) -> Vec<&'a [f64]> {
    gathered.iter().map(|x| x.as_ref()).collect()
}

/// Run `kernel` on the complete rows of `inputs` and scatter its output back: the
/// whole rule for one full computation. An input known complete is not scanned, and
/// with every row complete the inputs and the output pass through uncopied.
/// Unequal input lengths return the output type's default without running `kernel`.
pub fn on_complete_rows<T: Scatter + Default>(inputs: &[Input], kernel: impl FnOnce(&[&[f64]]) -> T) -> T {
    let vals = values(inputs);
    if !same_len(&vals) {
        return T::default();
    }
    let rows = CompleteRows::of(inputs);
    let gathered = gather(&rows, &vals);
    kernel(&views(&gathered)).scatter(&rows, vals.first().map_or(0, |x| x.len()))
}

/// Run `capture` — a carried-state capture — on the complete rows of `inputs`, so the
/// state it returns describes the last complete row. Unequal input lengths return the
/// state type's default without running `capture`.
pub fn state_on_complete_rows<T: Default>(inputs: &[&[f64]], capture: impl FnOnce(&[&[f64]]) -> T) -> T {
    if !same_len(inputs) {
        return T::default();
    }
    let rows = CompleteRows::of(&unknown(inputs));
    capture(&views(&gather(&rows, inputs)))
}

/// Run `resume` — a resume over the new rows `[from, n)` from `state`, the state as of
/// the last complete row before `from` — on the complete rows of `inputs`: its history
/// is every complete row before `from`, a missing new row is NaN, and with no complete
/// new row the state stays `state`. `resume(inputs, from, out)` appends rows `[from, n)` to `out`
/// and returns the state after them. Scans the whole history once (a resume reads a bounded
/// reach of it, which this layer does not know). Unequal input lengths return `None`
/// without appending to `out`.
pub fn resume_on_complete_rows(
    inputs: &[&[f64]],
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
    resume: impl FnOnce(&[&[f64]], usize, &mut Vec<f64>) -> Option<Vec<f64>>,
) -> Option<Vec<f64>> {
    let n = inputs.first().map_or(0, |x| x.len());
    if !same_len(inputs) || from > n { return None; }
    let rows = CompleteRows::of(&unknown(inputs));
    let at = out.len();
    if rows == CompleteRows::All {
        let next = resume(inputs, from, out);
        if next.is_none() {
            out.truncate(at);
        }
        return next;
    }
    let gathered = gather(&rows, inputs);
    let views = views(&gathered);
    let start = rows.before(from);
    let mut values = Vec::new();
    let next = resume(&views, start, &mut values)?;
    out.resize(at + n - from, f64::NAN);
    if start == height(&views) {
        return Some(state.to_vec());
    }
    for (i, v) in values.into_iter().enumerate() {
        out[at + rows.position(start + i) - from] = v;
    }
    Some(next)
}

/// Run `step` — a single-row resume at `row` from the state as of the last complete
/// row before it — on the complete rows of `inputs` up to `row`. A missing `row` is
/// `missing()` (its value NaN, the state not advanced); a `row` past the end is left
/// to `step`, which declines it. Unequal input lengths return `None` without calling
/// either closure.
pub fn step_on_complete_rows<T>(
    inputs: &[&[f64]],
    row: usize,
    missing: impl FnOnce() -> Option<T>,
    step: impl FnOnce(&[&[f64]], usize) -> Option<T>,
) -> Option<T> {
    if !same_len(inputs) {
        return None;
    }
    if row >= inputs.first().map_or(0, |x| x.len()) {
        return step(inputs, row);
    }
    if !complete(inputs, row) {
        return missing();
    }
    let upto: Vec<&[f64]> = inputs.iter().map(|x| &x[..=row]).collect();
    let rows = CompleteRows::of(&unknown(&upto));
    if rows == CompleteRows::All {
        return step(inputs, row);
    }
    step(&views(&gather(&rows, &upto)), rows.before(row))
}

fn unknown<'a>(inputs: &[&'a [f64]]) -> Vec<Input<'a>> {
    inputs.iter().map(|x| Input::new(x)).collect()
}

/// The rows a resume over the new rows `[from, n)` runs on, for a recursion whose
/// resume reads at most `reach` rows before its first new row. When [`in_place`]
/// holds for every input the resume reads the inputs as they are; otherwise it runs on
/// these gathered rows.
///
/// [`in_place`]: ResumeRows::in_place
#[derive(Clone, Debug, PartialEq)]
pub struct ResumeRows {
    /// Original positions, ascending: the last `reach` complete rows before the first
    /// new row (fewer when the series has fewer), then the complete new rows.
    pub rows: Vec<usize>,
    /// Where the new rows start in `rows`: the resume starts there.
    pub from: usize,
}

impl ResumeRows {
    /// Whether a resume from `from` can read the input `x` in place: its new rows and
    /// the `reach` rows before them are present. Allocation-free, and free outright for
    /// an input known to be complete — the live single-bar path.
    pub fn in_place(x: Input, from: usize, reach: usize) -> bool {
        from >= x.values.len() || !x.any_missing_from(from.saturating_sub(reach))
    }

    /// The rows a resume of `inputs` from `from` runs on.
    pub fn of(inputs: &[&[f64]], from: usize, reach: usize) -> ResumeRows {
        let n = height(inputs);
        let mut rows: Vec<usize> = (0..from.min(n))
            .rev()
            .filter(|&i| complete(inputs, i))
            .take(reach)
            .collect();
        rows.reverse();
        let start = rows.len();
        rows.extend((from..n).filter(|&i| complete(inputs, i)));
        ResumeRows { rows, from: start }
    }

    /// Whether any new row is complete (else the resume has nothing to run on).
    pub fn has_new(&self) -> bool {
        self.rows.len() > self.from
    }

    /// Append the gathered `values` at their positions among rows `[from, n)` to
    /// `out`; every missing new row is NaN.
    pub fn scatter(&self, n: usize, from: usize, values: Vec<f64>, out: &mut Vec<f64>) {
        let at = out.len();
        out.resize(at + n - from, f64::NAN);
        for (&i, v) in self.rows[self.from..].iter().zip(values) {
            out[at + i - from] = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f64 = f64::NAN;

    fn ins<'a>(x: &[&'a [f64]]) -> Vec<Input<'a>> {
        x.iter().map(|v| Input::new(v)).collect()
    }

    /// A column that knows it holds no missing value is taken at its word — no scan
    /// (that is the whole point; the frame keeps the fact honest); one that knows it
    /// does, or does not know, is scanned.
    #[test]
    fn a_known_complete_input_is_not_scanned() {
        let x = [1.0, NAN, 3.0];
        assert_eq!(
            CompleteRows::of(&[Input::known(&x, false)]),
            CompleteRows::All
        );
        assert!(ResumeRows::in_place(Input::known(&x, false), 2, 2));
        assert_eq!(
            CompleteRows::of(&[Input::known(&x, true)]),
            CompleteRows::Kept(vec![0, 2])
        );
        assert!(!ResumeRows::in_place(Input::known(&x, true), 2, 2));
        let y = [1.0, 2.0, 3.0];
        // mixed: only the unknown / missing one is scanned
        assert_eq!(
            CompleteRows::of(&[Input::known(&y, false), Input::new(&x)]),
            CompleteRows::Kept(vec![0, 2])
        );
        assert_eq!(Input::known(&y, false).values(), &y);
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn rows_are_classified_by_every_input() {
        let a = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(CompleteRows::of(&ins(&[&a[..]])), CompleteRows::All);
        let b = [NAN, NAN, 3.0, 4.0];
        assert_eq!(
            CompleteRows::of(&ins(&[&a[..], &b[..]])),
            CompleteRows::After(2)
        );
        let c = [1.0, NAN, 3.0, 4.0];
        assert_eq!(
            CompleteRows::of(&ins(&[&a[..], &c[..]])),
            CompleteRows::Kept(vec![0, 2, 3])
        );
        assert_eq!(
            CompleteRows::of(&ins(&[&b[..], &c[..]])),
            CompleteRows::After(2)
        );
        assert_eq!(
            CompleteRows::of(&ins(&[&[NAN, NAN][..]])),
            CompleteRows::After(2)
        );
        assert_eq!(CompleteRows::of(&ins(&[])), CompleteRows::All);
        // a long input exercises the chunked scan on both sides of a chunk boundary
        let mut long = [1.0; 21];
        assert_eq!(CompleteRows::of(&ins(&[&long[..]])), CompleteRows::All);
        long[3] = NAN;
        long[19] = NAN;
        let kept: Vec<usize> = (0..21).filter(|&i| i != 3 && i != 19).collect();
        assert_eq!(
            CompleteRows::of(&ins(&[&long[..]])),
            CompleteRows::Kept(kept)
        );
    }

    /// A per-row term that reads a missing input is missing, whatever value its formula
    /// came out as (a `max`, a comparison or a zero-base branch would step over it).
    #[test]
    fn a_term_reading_a_missing_input_is_missing() {
        assert!(any_of(&[1.0, NAN]) && any_of(&[1.0, f64::INFINITY]) && !any_of(&[]));
        assert_eq!(term(&[1.0, 2.0], 3.0), 3.0);
        assert!(term(&[1.0, NAN], NAN.max(1.0)).is_nan());
        assert!(term(&[f64::INFINITY], 0.0).is_nan());
        assert_eq!(terms(&[1.0], [1.0, 2.0]), [1.0, 2.0]);
        assert!(terms(&[NAN], [1.0, 2.0]).iter().all(|x| x.is_nan()));
    }

    /// A window holding a missing row is missing for exactly the rows whose window
    /// holds it; the rows before and after are left alone.
    #[test]
    fn a_window_holding_a_missing_row_is_blanked() {
        assert!(holds_missing(&[1.0, NAN]) && !holds_missing(&[1.0, 2.0]));
        let x = [1.0, 2.0, NAN, 4.0, 5.0, 6.0, NAN];
        let mut out = [9.0; 7];
        blank_windows(&mut out, &x, 3);
        assert_eq!(bits(&out), bits(&[9.0, 9.0, NAN, NAN, NAN, 9.0, NAN]));
        // span 1: the row itself only; nothing missing: untouched
        let mut out = [9.0; 7];
        blank_windows(&mut out, &x, 1);
        assert_eq!(bits(&out), bits(&[9.0, 9.0, NAN, 9.0, 9.0, 9.0, NAN]));
        let mut out = [9.0; 3];
        blank_windows(&mut out, &[1.0, 2.0, 3.0], 2);
        assert_eq!(out, [9.0; 3]);
        // Infinities use the same window rule as NaN.
        let mut out = [9.0; 4];
        blank_windows(&mut out, &[1.0, f64::INFINITY, 3.0, 4.0], 2);
        assert_eq!(bits(&out), bits(&[9.0, NAN, NAN, 9.0]));
    }

    #[test]
    fn scan_checks_every_lane_and_tail() {
        for len in 0..=70 {
            let clean: Vec<f64> = (0..len)
                .map(|i| match i % 4 {
                    0 => f64::MAX,
                    1 => -f64::MAX,
                    2 => -0.0,
                    _ => 0.0,
                })
                .collect();
            assert!(!any_missing(&clean), "clean length {len}");
            for i in 0..len {
                for bad in [f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    let mut x = clean.clone();
                    x[i] = bad;
                    assert!(any_missing(&x), "length {len}, lane {i}, {bad}");
                }
            }
        }
    }

    #[test]
    fn either_infinity_is_a_missing_row() {
        let x = [f64::INFINITY, 1.0, f64::NEG_INFINITY];
        assert_eq!(CompleteRows::of(&ins(&[&x[..]])), CompleteRows::Kept(vec![1]));
        assert!(is_missing(f64::INFINITY));
        assert!(is_missing(f64::NEG_INFINITY));
        assert!(is_missing(NAN));
    }

    #[test]
    fn gather_and_scatter_round_trip() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let all = CompleteRows::All;
        assert!(matches!(all.gather(&x), Cow::Borrowed(_)));
        assert_eq!(all.scatter(4, x.to_vec()), x.to_vec());
        let after = CompleteRows::After(1);
        assert_eq!(&*after.gather(&x), &[2.0, 3.0, 4.0]);
        assert_eq!(
            bits(&after.scatter(4, vec![5.0, 6.0, 7.0])),
            bits(&[NAN, 5.0, 6.0, 7.0])
        );
        let kept = CompleteRows::Kept(vec![0, 3]);
        assert_eq!(&*kept.gather(&x), &[1.0, 4.0]);
        assert_eq!(
            bits(&kept.scatter(4, vec![8.0, 9.0])),
            bits(&[8.0, NAN, NAN, 9.0])
        );
    }

    #[test]
    fn a_kernel_runs_on_the_complete_rows_only() {
        let running_sum = |x: &[&[f64]]| {
            x[0].iter()
                .scan(0.0, |s, v| {
                    *s += v;
                    Some(*s)
                })
                .collect::<Vec<f64>>()
        };
        let x = [1.0, 2.0, NAN, 3.0];
        assert_eq!(
            bits(&on_complete_rows(&[Input::new(&x)], running_sum)),
            bits(&[1.0, 3.0, NAN, 6.0])
        );
        let clean = [1.0, 2.0];
        assert_eq!(on_complete_rows(&[Input::new(&clean)], running_sum), vec![1.0, 3.0]);
        // known complete: taken at its word, never scanned
        assert_eq!(on_complete_rows(&[Input::known(&x, false)], running_sum).len(), 4);
    }

    /// A running sum carried as `[sum]`: the resume of [`a_kernel_runs_on_the_complete_rows_only`]'s kernel.
    fn running_resume(x: &[&[f64]], from: usize, state: &[f64], out: &mut Vec<f64>) -> Option<Vec<f64>> {
        let mut s = *state.first()?;
        out.reserve(x[0].len().saturating_sub(from));
        out.extend(x[0][from..].iter().map(|v| {
            s += v;
            s
        }));
        Some(vec![s])
    }

    #[test]
    fn a_resume_runs_on_the_complete_rows_of_its_history_and_new_rows() {
        let x = [1.0, NAN, 2.0, 3.0, NAN, 4.0];
        let run = |x: &[&[f64]], from: usize, out: &mut Vec<f64>| running_resume(x, from, &[10.0], out);
        let mut out = vec![-0.0];
        let next = resume_on_complete_rows(&[&x], 3, &[10.0], &mut out, run).unwrap();
        assert_eq!(bits(&out), bits(&[-0.0, 13.0, NAN, 17.0]));
        assert_eq!(next, vec![17.0]);
        // no complete new row: NaN, the state where it was
        out.truncate(1);
        let next = resume_on_complete_rows(&[&x[..5]], 4, &[10.0], &mut out, run).unwrap();
        assert_eq!(bits(&out), bits(&[-0.0, NAN]));
        assert_eq!(next, vec![10.0]);
        // complete rows, or nothing new: the resume runs as it is
        let clean = [1.0, 2.0];
        out.truncate(1);
        resume_on_complete_rows(&[&clean], 1, &[0.0], &mut out, run).unwrap();
        assert_eq!(bits(&out), bits(&[-0.0, 12.0]));
        out.truncate(1);
        resume_on_complete_rows(&[&x], 6, &[0.0], &mut out, run).unwrap();
        assert_eq!(bits(&out), bits(&[-0.0]));
        // a resume that declines is declined, preserving the caller's prefix
        assert!(resume_on_complete_rows(&[&x], 3, &[], &mut out, |x, f, out| running_resume(x, f, &[], out)).is_none());
        assert_eq!(bits(&out), bits(&[-0.0]));
        // even an arm that wrote before declining must leave the sink untouched
        assert!(resume_on_complete_rows(&[&clean], 1, &[], &mut out, |_, _, out| {
            out.push(9.0);
            None
        }).is_none());
        assert_eq!(bits(&out), bits(&[-0.0]));
    }

    #[test]
    fn a_single_row_resume_skips_a_missing_row() {
        let x = [1.0, NAN, 2.0];
        let step = |x: &[&[f64]], row: usize| x[0].get(row).map(|v| (row, *v));
        assert_eq!(step_on_complete_rows(&[&x], 2, || None, step), Some((1, 2.0)));
        assert_eq!(step_on_complete_rows(&[&x], 1, || Some((9, 9.0)), step), Some((9, 9.0)));
        assert_eq!(step_on_complete_rows(&[&x], 0, || None, step), Some((0, 1.0)));
        assert_eq!(step_on_complete_rows(&[&x], 3, || Some((9, 9.0)), step), None);
    }

    #[test]
    fn a_state_capture_and_every_output_shape_follow_the_complete_rows() {
        let x = [1.0, NAN, 2.0];
        assert_eq!(state_on_complete_rows(&[&x], |x| x[0].to_vec()), vec![1.0, 2.0]);
        let pair = on_complete_rows(&[Input::new(&x)], |x| (x[0].to_vec(), x[0].to_vec()));
        assert_eq!(bits(&pair.1), bits(&[1.0, NAN, 2.0]));
        let some = on_complete_rows(&[Input::new(&x)], |x| Some(x[0].to_vec()));
        assert_eq!(bits(&some.unwrap()), bits(&[1.0, NAN, 2.0]));
        assert!(on_complete_rows(&[Input::new(&x)], |_| None::<Vec<f64>>).is_none());
        let rows = CompleteRows::After(2);
        assert_eq!((rows.before(1), rows.before(3), rows.position(1)), (0, 1, 3));
        assert_eq!((CompleteRows::All.before(2), CompleteRows::All.position(2)), (2, 2));
    }

    #[test]
    fn a_resume_gathers_its_reach_and_the_complete_new_rows() {
        let rows = |rows: Vec<usize>, from: usize| ResumeRows { rows, from };
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert!(ResumeRows::in_place(Input::new(&x), 4, 2));
        assert!(ResumeRows::in_place(Input::new(&[NAN]), 1, 2)); // no new row
                                                                 // a missing row before the reach is never read
        let y = [NAN, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert!(ResumeRows::in_place(Input::new(&y), 4, 2));
        // a missing row inside the reach: take the reach from complete rows only
        let z = [1.0, 2.0, NAN, 4.0, 5.0, 6.0];
        assert!(!ResumeRows::in_place(Input::new(&z), 4, 2));
        assert_eq!(ResumeRows::of(&[&z[..]], 4, 2), rows(vec![1, 3, 4, 5], 2));
        // a missing new row
        let w = [1.0, 2.0, 3.0, 4.0, NAN, 6.0];
        assert!(!ResumeRows::in_place(Input::new(&w), 4, 2));
        let gathered = ResumeRows::of(&[&w[..]], 4, 2);
        assert_eq!(gathered, rows(vec![2, 3, 5], 2));
        assert!(gathered.has_new());
        let mut out = vec![-0.0];
        gathered.scatter(6, 4, vec![9.0], &mut out);
        assert_eq!(bits(&out), bits(&[-0.0, NAN, 9.0]));
        // a short history gives what it has
        assert_eq!(
            ResumeRows::of(&[&z[..]], 4, 9),
            rows(vec![0, 1, 3, 4, 5], 3)
        );
        // only missing new rows: nothing to run on
        assert!(!ResumeRows::of(&[&[1.0, NAN][..]], 1, 2).has_new());
    }
}
