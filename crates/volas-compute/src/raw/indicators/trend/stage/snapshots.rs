//! A moving-average pass can keep the producing kernel's compact words until
//! the enclosing command has consumed the intermediate values. Only the final
//! snapshot writer expands the recursive input tail.

use std::borrow::Cow;

use crate::state_words::StateWordWriter;
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Result, VolasError};

use crate::pass::{StateSink, States};

use super::{MaKind, MaStage, RecursiveKind, SmoothingCodec, Smoothed};

// A raw composite may feed warm-up NaNs into its next average. Only the
// raw pass needs to compact and restore those positions.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum NaNRows {
    /// The raw input has no warm-up rows.
    All,
    /// Leading warm-up rows precede a contiguous suffix.
    After(usize),
    /// Source positions retained after dropping arithmetic NaNs.
    Kept(Vec<usize>),
}

impl NaNRows {
    /// Storage of the row map retained by a complete-row pass.
    pub(super) fn allocated_bytes(&self) -> u128 {
        match self {
            Self::All | Self::After(_) => 0,
            Self::Kept(rows) => rows.capacity() as u128 * size_of::<usize>() as u128,
        }
    }

    pub(super) fn of(values: &[f64]) -> Self {
        Self::classify(values, |values, start| {
            Ok::<_, std::convert::Infallible>((start..values.len()).filter(|&row| !values[row].is_nan()).collect())
        }).unwrap()
    }

    pub(super) fn try_of(values: &[f64], workspace: &AdmittedWorkspace) -> Result<Self> {
        Self::classify(values, |values, start| {
            let indices = (start..values.len()).filter(|&row| !values[row].is_nan());
            let mut rows = workspace.alloc_vec(indices.clone().count(), 0)?;
            rows.extend(indices);
            Ok(rows)
        })
    }

    fn classify<E>(
        values: &[f64], gather: impl FnOnce(&[f64], usize) -> std::result::Result<Vec<usize>, E>,
    ) -> std::result::Result<Self, E> {
        let first = values.iter().position(|value| !value.is_nan()).unwrap_or(values.len());
        if values[first..].iter().any(|value| value.is_nan()) {
            return gather(values, first).map(Self::Kept);
        }
        Ok(if first == 0 { Self::All } else { Self::After(first) })
    }

    /// `x` restricted to the complete rows (borrowed unless interior rows are dropped).
    pub(super) fn gather<'a>(&self, x: &'a [f64]) -> Cow<'a, [f64]> {
        match self {
            NaNRows::All => Cow::Borrowed(x),
            NaNRows::After(start) => Cow::Borrowed(&x[*start..]),
            NaNRows::Kept(rows) => Cow::Owned(rows.iter().map(|&i| x[i]).collect()),
        }
    }

    /// Borrow complete slices and gather sparse inputs into admitted storage.
    pub(super) fn try_gather<'a>(&self, x: &'a [f64], workspace: AdmittedWorkspace) -> volas_core::Result<Cow<'a, [f64]>> {
        if let NaNRows::Kept(rows) = self {
            let mut values = workspace.alloc_vec(rows.len(), rows.capacity() as u128 * size_of::<usize>() as u128)?;
            values.extend(rows.iter().map(|&i| x[i]));
            Ok(Cow::Owned(values))
        } else {
            Ok(self.gather(x))
        }
    }

    /// How many complete rows come before `row`.
    pub(super) fn before(&self, row: usize) -> usize {
        match self {
            NaNRows::All => row,
            NaNRows::After(start) => row.saturating_sub(*start),
            NaNRows::Kept(rows) => rows.partition_point(|&i| i < row),
        }
    }

    /// Place `out`, computed over the complete rows, back at their original positions
    /// in a series of `n` rows; every missing row is NaN.
    pub(super) fn scatter(&self, n: usize, out: Vec<f64>) -> Vec<f64> {
        match self {
            NaNRows::All => out,
            NaNRows::After(start) => {
                let mut full = Vec::with_capacity(n);
                full.resize(*start, f64::NAN);
                full.extend(out);
                full
            }
            NaNRows::Kept(rows) => {
                let mut full = vec![f64::NAN; n];
                for (&i, v) in rows.iter().zip(out) {
                    full[i] = v;
                }
                full
            }
        }
    }

    /// Restore values in their existing buffer, allocating only the missing rows.
    pub(super) fn try_scatter(&self, n: usize, mut out: Vec<f64>, workspace: AdmittedWorkspace) -> volas_core::Result<Vec<f64>> {
        let len = out.len();
        match self {
            NaNRows::All => {}
            NaNRows::After(start) => {
                workspace.reserve(&mut out, n.saturating_sub(len), 0)?;
                out.resize(n, f64::NAN);
                out.copy_within(..len, *start);
                out[..*start].fill(f64::NAN);
            }
            NaNRows::Kept(rows) => {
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


#[doc(hidden)]
pub struct MaSnapshots<'a> {
    raw: States,
    recursive: Option<RecursiveKind>,
    period: usize,
    height: usize,
    input: Cow<'a, [f64]>,
    rows: NaNRows,
    pub(super) requested: Vec<usize>,
}

impl MaStage {
    /// Checkpoint width before a recursive stage writes its input tail.
    #[doc(hidden)]
    pub fn capture_kernel_words(self) -> usize {
        match self.kind {
            MaKind::Recursive(kind) => kind.kernel_len(),
            MaKind::Finite(_) => self.state_len(),
        }
    }

    /// Compute values and keep the snapshots unexpanded for a composite writer.
    #[doc(hidden)]
    pub fn capture_pass<'a>(
        self, data: &'a [f64], origin: usize, marks: &[usize],
        workspace: Option<AdmittedWorkspace>,
    ) -> Result<Option<(Vec<f64>, MaSnapshots<'a>)>> {
        if let MaKind::Recursive(kind) = self.kind {
            if !kind.can_capture(self.period, data.len()) { return Ok(None); }
            return kind.capture_pass(data, self.period, marks, workspace).map(Some);
        }
        let mut raw = sink(marks.iter().copied(), self.capture_kernel_words(), workspace)?;
        let values = self.pass(data, origin, &mut raw);
        raw.take_error()?;
        Ok(values.map(|values| (values, MaSnapshots {
            raw, recursive: None, period: self.period, height: data.len(),
            input: Cow::Borrowed(data), rows: NaNRows::All, requested: Vec::new(),
        })))
    }
}

impl RecursiveKind {
    pub(super) fn capture_pass<'a>(
        self, data: &'a [f64], period: usize, marks: &[usize],
        workspace: Option<AdmittedWorkspace>,
    ) -> Result<(Vec<f64>, MaSnapshots<'a>)> {
        let (rows, input) = match &workspace {
            Some(space) => {
                let rows = NaNRows::try_of(data, space)?;
                let input = rows.try_gather(data, space.clone())?;
                (rows, input)
            }
            None => {
                let rows = NaNRows::of(data);
                let input = rows.gather(data);
                (rows, input)
            }
        };
        let retained = rows.allocated_bytes() + match &input {
            Cow::Borrowed(_) => 0,
            Cow::Owned(values) => values.capacity() as u128 * 8,
        };
        let terminal = data.len().saturating_sub(1);
        let mut requested = reserve(marks.len(), workspace.as_ref(), retained)?;
        requested.extend(marks.iter().copied().filter(|&end| end > 0 && end < terminal));
        let space = workspace.map(|space| space.with_resident(retained + requested.capacity() as u128 * 8));
        let mut raw = sink(requested.iter().map(|&end| rows.before(end)), self.kernel_len(), space.clone())?;
        let values = match self {
            Self::Ema if self.is_ema_identity(period) => {
                let mut values = reserve(input.len(), space.as_ref(), raw.resident_bytes())?;
                values.extend_from_slice(&input);
                values
            }
            Self::Ema => SmoothingCodec::ema(period).pass(&input, &mut raw),
            Self::Dema => super::super::dema_pass(&input, period, &mut raw),
            Self::Tema => super::super::tema_pass(&input, period, &mut raw),
            Self::Kama => super::super::kama_pass(&input, period, 0, &mut raw),
            Self::Mama => crate::raw::indicators::mama_pass(&input, 0.5, 0.05, false, &mut raw),
            Self::T3 => super::super::t3_pass(&input, period, 0.7, &mut raw),
        };
        raw.take_error()?;
        let values = match space {
            Some(space) => rows.try_scatter(data.len(), values, space.with_resident(raw.snapshot_bytes()))?,
            None => rows.scatter(data.len(), values),
        };
        Ok((values, MaSnapshots { raw, recursive: Some(self), period, height: data.len(), input, rows, requested }))
    }
}

fn reserve<T>(count: usize, workspace: Option<&AdmittedWorkspace>, live: u128) -> Result<Vec<T>> {
    match workspace {
        Some(workspace) => workspace.alloc_vec(count, live),
        None => volas_core::reserve_rows(count, "moving average snapshots"),
    }
}

fn sink(
    marks: impl ExactSizeIterator<Item = usize>, width: usize, workspace: Option<AdmittedWorkspace>,
) -> Result<States> {
    let mut requested = reserve(marks.len(), workspace.as_ref(), 0)?;
    requested.extend(marks);
    let planned = requested.len().saturating_mul(width);
    States::try_with_workspace(requested, planned, workspace)
}

impl MaSnapshots<'_> {
    pub fn allocated_bytes(&self) -> u128 {
        self.raw.snapshot_bytes()
            + self.rows.allocated_bytes()
            + self.requested.capacity() as u128 * 8
            + match &self.input {
                Cow::Borrowed(_) => 0,
                Cow::Owned(values) => values.capacity() as u128 * 8,
            }
    }

    /// Whether this stage has a state at the selected output boundary.
    pub fn has(&self, end: usize) -> bool {
        self.boundary(end).is_some()
    }

    /// Append the state at `end` in the usual stage wire format. A boundary
    /// without a state (see [`Self::has`]) is rejected before any word is written.
    pub fn write(&self, end: usize, out: &mut StateWordWriter<'_>) -> Result<()> {
        let boundary = self.boundary(end).ok_or_else(|| {
            VolasError::Value(format!("the moving-average capture holds no state at row {end}"))
        })?;
        let (kind, count, kernel) = match boundary {
            Boundary::Finite(words) => return out.extend_from_slice(words),
            Boundary::Seeding(kind, count) => {
                out.push(count as f64)?;
                out.resize(out.len() + kind.state_len(self.period) - 1 - count, 0.0)?;
                return out.extend_from_slice(&self.input[..count]);
            }
            Boundary::Seeded(kind, count, kernel) => (kind, count, kernel),
        };
        let seed = kind.seed_len(self.period);
        out.push(seed as f64)?;
        match kernel {
            Kernel::Words(words) => out.extend_from_slice(words)?,
            Kernel::Identity => {
                let mut words = [0.0; SmoothingCodec::WORDS];
                Smoothed::plain(self.input[count - 1]).write_snapshot(&mut words);
                out.extend_from_slice(&words)?;
            }
        }
        out.resize(out.len() + (seed + 1).saturating_sub(count), 0.0)?;
        out.extend_from_slice(&self.input[count.saturating_sub(seed + 1)..count])
    }

    /// The one owner of which boundaries hold a state and where it lies.
    fn boundary(&self, end: usize) -> Option<Boundary<'_>> {
        if end > self.height { return None; }
        let Some(kind) = self.recursive else {
            return self.raw.snapshot(end, self.height).map(Boundary::Finite);
        };
        // Complete inputs before a boundary inside the rows.
        let count = self.rows.before(end);
        if count < kind.seed_len(self.period) {
            Some(Boundary::Seeding(kind, count))
        } else if kind.is_ema_identity(self.period) {
            Some(Boundary::Seeded(kind, count, Kernel::Identity))
        } else {
            let words = self.raw.snapshot(count, self.input.len())?;
            Some(Boundary::Seeded(kind, count, Kernel::Words(words)))
        }
    }
}

/// The state a capture holds at one output boundary.
enum Boundary<'s> {
    /// A finite stage's own words.
    Finite(&'s [f64]),
    /// A recursive stage before its seed, after `count` complete inputs.
    Seeding(RecursiveKind, usize),
    /// A seeded recursive stage after `count` complete inputs.
    Seeded(RecursiveKind, usize, Kernel<'s>),
}

/// A seeded recursive kernel: EMA(1) is its newest complete input.
enum Kernel<'s> {
    Words(&'s [f64]),
    Identity,
}
