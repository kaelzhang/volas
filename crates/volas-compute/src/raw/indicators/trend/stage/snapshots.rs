//! A moving-average pass can keep the producing kernel's compact words until
//! the enclosing command has consumed the intermediate values. Only the final
//! snapshot writer expands the recursive input tail.

use std::borrow::Cow;

use volas_core::dataframe::StateWordWriter;
use volas_core::materialization::AdmittedWorkspace;
use volas_core::Result;

use crate::missing::{CompleteRows, Input};
use crate::pass::{StateSink, States};

use super::{MaKind, MaStage, RecursiveKind, SmoothingCodec, SmoothingState};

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
        let mut raw = sink(marks.iter().copied(), self.state_len(), workspace)?;
        let values = self.pass(data, origin, &mut raw);
        raw.take_error()?;
        Ok(values.map(|values| (values, MaSnapshots {
            raw, recursive: None, period: self.period, height: data.len(),
            input: Cow::Borrowed(data), rows: CompleteRows::All, requested: Vec::new(),
        })))
    }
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
        if let Some(kind) = self.recursive {
            let count = self.rows.before(end);
            return count < kind.seed_len(self.period) || kind.is_ema_identity(self.period)
                || self.raw.snapshot(count, self.input.len()).is_some();
        }
        self.raw.snapshot(end, self.height).is_some()
    }

    /// Append a previously checked state in the usual stage wire format.
    pub fn write(&self, end: usize, out: &mut StateWordWriter<'_>) -> Result<()> {
        let Some(kind) = self.recursive else {
            return out.extend_from_slice(self.raw.snapshot(end, self.height).expect("finite stage snapshot"));
        };
        let seed = kind.seed_len(self.period);
        let count = self.rows.before(end);
        if count >= seed {
            out.push(seed as f64)?;
            if kind.is_ema_identity(self.period) {
                let mut words = [0.0; SmoothingCodec::WORDS];
                SmoothingState::plain(self.input[count - 1]).write_snapshot(&mut words);
                out.extend_from_slice(&words)?;
            } else {
                out.extend_from_slice(self.raw.snapshot(count, self.input.len()).expect("recursive stage snapshot"))?;
            }
            out.resize(out.len() + (seed + 1).saturating_sub(count), 0.0)?;
            out.extend_from_slice(&self.input[count.saturating_sub(seed + 1)..count])
        } else {
            out.push(count as f64)?;
            out.resize(out.len() + kind.state_len(self.period) - 1 - count, 0.0)?;
            out.extend_from_slice(&self.input[..count])
        }
    }
}
