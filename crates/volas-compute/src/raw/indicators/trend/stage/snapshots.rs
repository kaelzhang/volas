//! A moving-average pass can keep the producing kernel's compact words until
//! the enclosing command has consumed the intermediate values. Only the final
//! snapshot writer expands the recursive input tail.

use std::borrow::Cow;

use volas_core::dataframe::StateWordWriter;
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Result, VolasError};

use crate::missing::{CompleteRows, Input};
use crate::pass::{KernelCaptureLayout, StateSink, States, capture_arena_bytes};

use super::{MaKind, MaStage, RecursiveKind, SmoothingCodec, Smoothed};

#[doc(hidden)]
pub struct MaSnapshots<'a> {
    raw: States,
    recursive: Option<RecursiveKind>,
    period: usize,
    height: usize,
    input: Cow<'a, [f64]>,
    rows: CompleteRows,
    pub(super) requested: Vec<usize>,
}

impl MaStage {
    /// Compact T3 capture over a borrowed, complete input column.
    pub fn t3_capture_layout(self, rows: usize, marks: usize) -> Option<KernelCaptureLayout> {
        let MaKind::Recursive(RecursiveKind::T3) = self.kind else { return None; };
        if !self.can_capture(rows) { return None; }
        let (retained, peak) = compact_capture_bytes(marks, self.capture_kernel_words());
        let output = (rows as u128).saturating_mul(size_of::<f64>() as u128);
        Some(KernelCaptureLayout {
            kernel_words: self.state_len(),
            retained_bytes: output.saturating_add(retained),
            peak_bytes: output.saturating_add(peak),
        })
    }

    /// An EMA child borrows the finite suffix and expands its output in place.
    /// The short allocation can still be live if the scatter realloc moves it.
    pub(in crate::raw::indicators) fn ema_snapshot_peak(rows: usize, leading: usize, marks: usize) -> u128 {
        let (retained, peak) = compact_capture_bytes(marks, RecursiveKind::Ema.kernel_len());
        let word = size_of::<f64>() as u128;
        let short = (rows.saturating_sub(leading) as u128).saturating_mul(word);
        let full = (rows as u128).saturating_mul(word);
        if leading == 0 {
            peak.saturating_add(full)
        } else {
            peak.saturating_add(short).max(retained.saturating_add(short).saturating_add(full))
        }
    }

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
            input: Cow::Borrowed(data), rows: CompleteRows::All, requested: Vec::new(),
        })))
    }
}

fn compact_capture_bytes(marks: usize, width: usize) -> (u128, u128) {
    let (retained, peak) = capture_arena_bytes(marks, width);
    // Both the original row counts and the mapped sink counts stay in MaSnapshots.
    let mark_lists = (marks as u128).saturating_mul(2 * size_of::<usize>() as u128);
    let terminals = (width as u128).saturating_mul(2 * size_of::<f64>() as u128);
    let fixed = mark_lists.saturating_add(terminals);
    (retained.saturating_add(fixed), peak.saturating_add(fixed))
}

impl RecursiveKind {
    pub(super) fn capture_pass<'a>(
        self, data: &'a [f64], period: usize, marks: &[usize],
        workspace: Option<AdmittedWorkspace>,
    ) -> Result<(Vec<f64>, MaSnapshots<'a>)> {
        let reads = [Input::new(data)];
        let (rows, input) = match &workspace {
            Some(space) => {
                let rows = CompleteRows::try_of(&reads, space.clone())?;
                let input = rows.try_gather(data, space.clone())?;
                (rows, input)
            }
            None => {
                let rows = CompleteRows::of(&reads);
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
