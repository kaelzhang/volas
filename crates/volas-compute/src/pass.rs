//! A kernel pass may publish its last two continuation states along with its values.
//! The value-only sink is zero-sized: its callbacks (including state serialization)
//! disappear from the batch loop. A capturing sink serializes terminal rows and requested anchor rows.

use volas_core::materialization::AdmittedWorkspace;

mod value;
pub use value::ValueSink;
pub(crate) use value::scratch;

/// Storage owned by a kernel producing values and continuation snapshots.
pub struct KernelCaptureLayout {
    pub kernel_words: usize,
    pub retained_bytes: u128,
    pub peak_bytes: u128,
}

/// Retained and peak bytes for an arena filled one fixed-width mark at a time.
pub fn capture_arena_bytes(count: usize, words_per_mark: usize) -> (u128, u128) {
    KernelPoints::arena_bytes(count, words_per_mark, count.saturating_sub(1).saturating_mul(words_per_mark))
}

/// Transient kernel publication storage. Offsets delimit opaque kernel words; only
/// the directive continuation owner frames them into persisted continuation states.
pub struct KernelPoints {
    rows: Vec<(usize, std::ops::Range<usize>)>,
    words: Vec<f64>,
    error: Option<volas_core::VolasError>,
    max_rows: usize,
    max_words: usize,
    workspace: Option<AdmittedWorkspace>,
}

impl Default for KernelPoints {
    fn default() -> Self {
        Self { rows: Vec::new(), words: Vec::new(), error: None, max_rows: usize::MAX, max_words: usize::MAX, workspace: None }
    }
}

impl KernelPoints {
    pub(crate) const INITIAL_WORDS_PER_MARK: usize = 4;

    fn storage_bytes(rows: usize, words: usize) -> u128 {
        (rows as u128)
            .saturating_mul(std::mem::size_of::<(usize, std::ops::Range<usize>)>() as u128)
            .saturating_add((words as u128).saturating_mul(std::mem::size_of::<f64>() as u128))
    }

    fn arena_bytes(count: usize, width: usize, previous_words: usize) -> (u128, u128) {
        let words = count.saturating_mul(width);
        let retained = Self::storage_bytes(count, words);
        let initial = words.min(count.saturating_mul(Self::INITIAL_WORDS_PER_MARK));
        let old = initial.max(previous_words);
        let growth = if old < words { Self::storage_bytes(0, old) } else { 0 };
        (retained, retained.saturating_add(growth))
    }

    /// Storage when a transform or composition reserves all words before writing.
    pub fn reserved_capture_bytes(count: usize, words_per_mark: usize) -> (u128, u128) {
        Self::arena_bytes(count, words_per_mark, 0)
    }

    /// Admit and fallibly reserve one batch's snapshot metadata and word arena.
    pub fn try_with_budget(count: usize, words: usize) -> volas_core::Result<Self> {
        Self::try_with_workspace(count, words, None)
    }

    /// Reserve snapshot storage from the workspace of the producing pass.
    pub fn try_with_workspace(count: usize, words: usize, workspace: Option<AdmittedWorkspace>) -> volas_core::Result<Self> {
        let mut points = Self { max_rows: count, max_words: words, workspace, ..Self::default() };
        points.check(words.max(count), Self::storage_bytes(count, words))?;
        points.rows = points.alloc(count, 0)?;
        let initial = words.min(count.saturating_mul(Self::INITIAL_WORDS_PER_MARK));
        points.words = points.alloc(initial, points.allocated_bytes())?;
        Ok(points)
    }

    fn alloc<T>(&self, count: usize, live: u128) -> volas_core::Result<Vec<T>> {
        match &self.workspace {
            Some(workspace) => workspace.alloc_vec(count, live),
            None => volas_core::reserve_rows(count, "kernel snapshots"),
        }
    }

    fn check(&self, count: usize, bytes: u128) -> volas_core::Result<()> {
        match &self.workspace {
            Some(workspace) => workspace.check(count, bytes),
            None => volas_core::admit_bytes(count, bytes, "kernel snapshots"),
        }
    }

    /// Number of captured snapshot rows.
    pub fn len(&self) -> usize { self.rows.len() }

    /// Whether no snapshot rows have been captured yet.
    pub fn is_empty(&self) -> bool { self.rows.is_empty() }

    /// Total `f64` words currently stored across captured snapshots.
    pub fn words_len(&self) -> usize { self.words.len() }

    /// Bytes currently held by the row table and word buffer capacities.
    pub fn allocated_bytes(&self) -> u128 {
        Self::storage_bytes(self.rows.capacity(), self.words.capacity())
    }

    /// Any deferred host-memory or allocation error recorded during capture.
    pub fn error(&self) -> Option<&volas_core::VolasError> { self.error.as_ref() }

    /// Propagate any deferred capture error, clearing it from the arena.
    pub fn take_error(&mut self) -> volas_core::Result<()> {
        if let Some(err) = self.error.take() { Err(err) } else { Ok(()) }
    }

    fn set_error(&mut self, err: volas_core::VolasError) {
        if self.error.is_none() { self.error = Some(err); }
    }

    /// Admit and reserve exact storage for `rows` additional rows and `words` words.
    pub fn try_reserve_exact(&mut self, rows: usize, words: usize) -> volas_core::Result<()> {
        let total_rows = self.rows.len().saturating_add(rows);
        let total_words = self.words.len().saturating_add(words);
        let bytes = Self::storage_bytes(
            total_rows.max(self.rows.capacity()),
            total_words.max(self.words.capacity()),
        );
        self.check(total_words.max(total_rows), bytes)?;
        if total_rows > self.max_rows || total_words > self.max_words {
            return Err(volas_core::VolasError::Memory("kernel snapshots exceed the directive plan".into()));
        }
        if let Some(workspace) = &self.workspace {
            workspace.reserve(&mut self.rows, rows, self.words.capacity() as u128 * 8)?;
            workspace.reserve(&mut self.words, words, Self::storage_bytes(self.rows.capacity(), 0))?;
        } else {
            volas_core::reserve_row_storage(total_rows, "kernel snapshots", |_| self.rows.try_reserve_exact(rows))?;
            volas_core::reserve_row_storage(total_words, "kernel snapshots", |_| self.words.try_reserve_exact(words))?;
        }
        Ok(())
    }

    /// Publish directly into the arena after admitting and reserving `width` words.
    pub fn try_capture(
        &mut self,
        end: usize,
        width: usize,
        write: impl FnOnce(&mut Vec<f64>),
    ) -> volas_core::Result<()> {
        self.try_capture_if(end, width, |words| { write(words); true })
    }

    /// A composition publishes only when all required component states exist.
    pub fn try_capture_if(
        &mut self,
        end: usize,
        width: usize,
        write: impl FnOnce(&mut Vec<f64>) -> bool,
    ) -> volas_core::Result<()> {
        self.try_reserve_exact(1, width)?;
        let start = self.words.len();
        if !write(&mut self.words) {
            self.words.truncate(start);
            return Ok(());
        }
        let stop = self.words.len();
        if stop > self.max_words {
            self.words.truncate(start);
            return Err(volas_core::VolasError::Memory("kernel snapshots exceed the directive plan".into()));
        }
        self.rows.push((end, start..stop));
        Ok(())
    }

    /// Borrow published states in row order.
    pub fn iter(&self) -> impl Iterator<Item = (usize, &[f64])> {
        self.rows.iter().map(|(end, range)| (*end, &self.words[range.clone()]))
    }

    /// Borrow one row's published kernel state.
    pub fn at(&self, end: usize) -> Option<&[f64]> {
        let at = self.rows.binary_search_by_key(&end, |(row, _)| *row).ok()?;
        Some(&self.words[self.rows[at].1.clone()])
    }

    /// Walk an ascending series of requested rows once, including repeated rows.
    pub fn cursor(&self) -> KernelCursor<'_> { KernelCursor { points: self, at: 0 } }

    /// A child pass's rows become the enclosing pass's rows.
    pub fn restore_offset(&mut self, start: usize) {
        for (end, _) in &mut self.rows { *end += start; }
    }

    /// Transform a composition's publication into a fallibly admitted arena.
    pub fn try_transform(
        &mut self,
        planned_words: usize,
        write: impl FnMut(usize, &[f64], &mut Vec<f64>) -> bool,
    ) -> volas_core::Result<()> {
        self.try_transform_in(self.workspace.clone(), planned_words, write)
    }

    /// Transform while using the workspace remaining after the caller's live buffers.
    pub fn try_transform_in(
        &mut self,
        workspace: Option<AdmittedWorkspace>,
        planned_words: usize,
        mut write: impl FnMut(usize, &[f64], &mut Vec<f64>) -> bool,
    ) -> volas_core::Result<()> {
        self.take_error()?;
        let count = self.rows.len();
        let total_bytes = self
            .allocated_bytes()
            .saturating_add(Self::storage_bytes(count, planned_words));
        if let Some(workspace) = &workspace {
            workspace.check(planned_words.max(count), total_bytes)?;
        } else {
            volas_core::admit_bytes(planned_words.max(count), total_bytes, "kernel snapshots")?;
        }
        let scratch = workspace.as_ref().map(|space| space.with_resident(self.allocated_bytes()));
        let mut next = Self::try_with_workspace(count, planned_words, scratch)?;
        next.try_reserve_exact(count, planned_words)?;
        for (end, state) in self.iter() {
            next.try_capture_if(end, 0, |words| write(end, state, words))?;
        }
        next.workspace = self.workspace.take();
        *self = next;
        Ok(())
    }
}

/// A forward lookup over one publication arena. Requested row counts must ascend;
/// duplicate counts reuse the same borrowed state without advancing the cursor.
pub struct KernelCursor<'a> {
    points: &'a KernelPoints,
    at: usize,
}

impl<'a> KernelCursor<'a> {
    /// Borrow a requested state, skipping only earlier publications.
    pub fn seek(&mut self, end: usize) -> Option<&'a [f64]> {
        while self.points.rows.get(self.at).is_some_and(|(row, _)| *row < end) { self.at += 1; }
        let (row, range) = self.points.rows.get(self.at)?;
        (*row == end).then(|| &self.points.words[range.clone()])
    }
}

/// Where a batch kernel publishes a row's state.
///
/// The publication schedule belongs to the kernels: each span end it returns bounds an
/// unchecked kernel loop, so the trait is sealed to [`States`] and the value-only `()`.
/// A caller's own schedule does not compile:
///
/// ```compile_fail,E0277
/// use volas_compute::{pass::StateSink, raw::indicators::mama_pass};
///
/// #[derive(Default)]
/// struct Past;
/// impl StateSink for Past {
///     const CAPTURE: bool = true;
///     fn next_end(&self, _: usize, len: usize) -> usize { len + 4096 }
///     fn record(&mut self, _: usize, _: usize, _: impl FnOnce(&mut Vec<f64>)) {}
///     fn compose(&mut self, _: usize, _: &[&Self], _: usize, _: impl Fn(usize, &mut Vec<f64>)) {}
/// }
/// let price: Vec<f64> = (0..40).map(|i| 100.0 + (i as f64).sin()).collect();
/// mama_pass(&price, 0.5, 0.05, false, &mut Past);
/// ```
pub trait StateSink: Default + sealed::Sealed {
    /// Workspace of the directive that owns this pass, if one was admitted.
    fn workspace(&self) -> Option<AdmittedWorkspace> { None }
    /// Bytes of this sink's allocations to include when reserving scratch.
    fn resident_bytes(&self) -> u128 { 0 }

    /// Run a component while its caller's scratch remains live.
    #[inline(always)]
    fn with_resident<T>(&mut self, _bytes: u128, run: impl FnOnce(&mut Self) -> T) -> T {
        run(self)
    }

    /// Reserve writable output from the same workspace that owns publications.
    #[inline(always)]
    fn output(&mut self, len: usize, fill: f64) -> Option<Vec<f64>> {
        Some(vec![fill; len])
    }
    /// Preserve a nested pass's allocation error for its fallible entry point.
    fn allocation_failed(&mut self, _error: volas_core::VolasError) {}
    /// A component pass with the same requested snapshot rows.
    fn child(&self) -> Self { Self::default() }
    /// Discard snapshots from a speculative pass before its careful replacement.
    fn restart(&mut self) { *self = self.child(); }
    /// A pass starting after a leading warm-up prefix.
    fn shifted(&self, _start: usize) -> Self { self.child() }
    /// Restore snapshots to the caller's row coordinates.
    fn restore_offset(&mut self, _start: usize) {}
    /// Positive snapshot row counts requested by the caller, in strictly ascending order.
    fn marks(&self) -> &[usize] { &[] }
    /// Pre-admit and reserve snapshot storage for `count` marks totaling `words` `f64`s.
    /// Returns `false` if admission or reservation failed, recording the error on `self`.
    fn reserve_points(&mut self, _count: usize, _words: usize) -> bool { true }
    /// Propagate any deferred capture error from child sinks into `self`.
    fn adopt_errors(&mut self, _stages: &[&Self]) {}
    /// End row count of the next publication span, including terminal rows: for
    /// `start <= len`, always in `start..=len`, so it bounds the kernels' unchecked spans.
    #[inline(always)]
    fn next_end(&self, _start: usize, len: usize) -> usize { len }
    /// Whether state publication is requested.
    const CAPTURE: bool;
    /// Publish terminal or requested snapshot states, lazily avoiding per-row copies.
    fn record(&mut self, row: usize, len: usize, state: impl FnOnce(&mut Vec<f64>));
    /// Publish a state whose known word width `width` is admitted and reserved fallibly.
    #[inline(always)]
    fn record_sized(&mut self, row: usize, len: usize, _width: usize, state: impl FnOnce(&mut Vec<f64>)) {
        self.record(row, len, state);
    }
    /// Publish a composition only when all its component stages have terminal states.
    fn compose(&mut self, len: usize, stages: &[&Self], tail_words: usize, tail: impl Fn(usize, &mut Vec<f64>));
}

/// The seal: the kernels trust only the schedules defined here.
mod sealed {
    pub trait Sealed {}
    impl Sealed for () {}
    impl Sealed for super::States {}
    impl Sealed for super::ValueSink {}
}

impl StateSink for () {
    const CAPTURE: bool = false;
    #[inline(always)]
    fn compose(&mut self, _: usize, _: &[&Self], _: usize, _: impl Fn(usize, &mut Vec<f64>)) {}
    #[inline(always)]
    fn record(&mut self, _: usize, _: usize, _: impl FnOnce(&mut Vec<f64>)) {}
}

fn try_copy_marks(src: &[usize], offset: usize, workspace: Option<AdmittedWorkspace>) -> volas_core::Result<Vec<usize>> {
    let mut marks = match workspace {
        Some(workspace) => workspace.alloc_vec(src.len(), size_of_val(src) as u128)?,
        None => volas_core::reserve_rows(src.len(), "kernel snapshots")?,
    };
    marks.extend(src.iter().map(|&end| end - offset));
    Ok(marks)
}

/// The terminal states of the same kernel pass that produced the values.
#[derive(Default)]
pub struct States {
    /// State after the last row.
    pub after: Option<Vec<f64>>,
    /// State before the last row.
    pub before: Option<Vec<f64>>,
    /// Requested row counts, separate from the terminal publication.
    marks: Vec<usize>,
    /// Kernel states captured at requested row counts in the producing pass.
    pub points: KernelPoints,
    /// Cursor into requested marks for constant-time row publication.
    next_mark: usize,
    /// Next row count needing publication, including terminal rows.
    next_capture: usize,
    output_bytes: u128,
    workspace: Option<AdmittedWorkspace>,
}

impl States {
    pub(crate) fn snapshot(&self, end: usize, len: usize) -> Option<&[f64]> {
        if end == len { self.after.as_deref() }
        else if end + 1 == len { self.before.as_deref() }
        else { self.points.at(end) }
    }

    pub(crate) fn snapshot_bytes(&self) -> u128 {
        self.resident_bytes() - self.output_bytes
    }

    /// Request snapshots at positive row counts, pre-admitting and reserving
    /// `planned_words` of snapshot storage.
    pub fn try_with_marks(marks: Vec<usize>, planned_words: usize) -> volas_core::Result<Self> {
        Self::try_with_workspace(marks, planned_words, None)
    }

    /// Request snapshots within an already admitted directive workspace.
    pub fn try_with_workspace(mut marks: Vec<usize>, planned_words: usize, workspace: Option<AdmittedWorkspace>) -> volas_core::Result<Self> {
        marks.sort_unstable();
        marks.dedup();
        if marks.first() == Some(&0) { marks.remove(0); }
        Self::try_with_ordered_marks(marks, planned_words, workspace)
    }

    /// Request snapshots at positive row counts. The pass ignores counts beyond its
    /// output and captures each requested row once, in ascending order.
    pub fn with_marks(marks: Vec<usize>) -> Self {
        let planned = (volas_core::host_memory() as usize / 8).saturating_sub(marks.len().saturating_mul(3));
        Self::try_with_marks(marks, planned).unwrap_or_else(Self::failed)
    }

    fn try_with_ordered_marks(marks: Vec<usize>, planned_words: usize, workspace: Option<AdmittedWorkspace>) -> volas_core::Result<Self> {
        let resident = marks.capacity() as u128 * size_of::<usize>() as u128;
        let points = KernelPoints::try_with_workspace(marks.len(), planned_words, workspace.as_ref().map(|space| space.with_resident(resident)))?;
        Ok(Self { points, marks, workspace, ..Self::default() })
    }

    fn failed(err: volas_core::VolasError) -> Self {
        let mut states = Self::default();
        states.fail(err);
        states
    }

    fn fail(&mut self, err: volas_core::VolasError) {
        self.points.set_error(err);
        self.after = None;
        self.before = None;
        self.marks.clear();
        self.next_mark = 0;
        self.next_capture = usize::MAX;
    }

    /// Propagate any deferred allocation or host-memory error recorded during capture.
    pub fn take_error(&mut self) -> volas_core::Result<()> {
        self.points.take_error()
    }

    fn allocated_bytes(&self) -> u128 {
        self.points.allocated_bytes()
            + self.before.as_ref().map_or(0, Vec::capacity) as u128 * 8
            + self.after.as_ref().map_or(0, Vec::capacity) as u128 * 8
            + self.output_bytes
    }

    #[cold]
    fn record_at(&mut self, end: usize, len: usize, width: usize, state: impl FnOnce(&mut Vec<f64>)) {
        while self.marks.get(self.next_mark).is_some_and(|&mark| mark < end) { self.next_mark += 1; }
        if end + 1 == len || end == len {
            match self.points.alloc(width, self.allocated_bytes()) {
                Ok(mut words) => {
                    state(&mut words);
                    if end == len { self.after = Some(words); } else { self.before = Some(words); }
                }
                Err(err) => { self.fail(err); return; }
            }
        } else if self.marks.get(self.next_mark) == Some(&end) {
            let live = self.allocated_bytes() - self.points.allocated_bytes();
            let workspace = self.points.workspace.take();
            self.points.workspace = workspace.as_ref().map(|space| space.with_resident(live));
            let width = if width == 0 { 128.min(self.points.max_words.saturating_sub(self.points.words_len())) } else { width };
            let capture = self.points.try_capture(end, width, state);
            self.points.workspace = workspace;
            if let Err(err) = capture {
                self.fail(err);
                return;
            }
        }
        while self.marks.get(self.next_mark).is_some_and(|&mark| mark <= end) { self.next_mark += 1; }
        self.next_capture = if end + 1 < len {
            self.marks.get(self.next_mark).copied().unwrap_or(len - 1).min(len - 1)
        } else { len };
    }

    /// The state after the last row, or the one before it.
    fn terminal(&self, last: bool) -> Option<&[f64]> {
        if last { self.after.as_deref() } else { self.before.as_deref() }
    }

    fn compose_checked(
        &mut self,
        len: usize,
        stages: &[&Self],
        tail_words: usize,
        tail: impl Fn(usize, &mut Vec<f64>),
    ) -> volas_core::Result<()> {
        let stages_bytes: u128 = stages.iter().map(|stage| stage.resident_bytes()).sum();
        let mut cursors = self.points.alloc::<KernelCursor<'_>>(stages.len(), self.allocated_bytes() + stages_bytes)?;
        cursors.extend(stages.iter().map(|stage| stage.points.cursor()));
        let mut mark_count = 0usize;
        let mut mark_words = 0usize;
        for &end in self.marks.iter().take_while(|&&end| end < len.saturating_sub(1)) {
            let mut row_words = tail_words;
            let mut complete = true;
            for cursor in &mut cursors {
                let Some(part) = cursor.seek(end) else { complete = false; break; };
                row_words = row_words.saturating_add(part.len());
            }
            if complete {
                mark_count += 1;
                mark_words = mark_words.saturating_add(row_words);
            }
        }
        let stages_bytes = stages_bytes + cursors.capacity() as u128 * size_of::<KernelCursor<'_>>() as u128;
        let composed_bytes = KernelPoints::storage_bytes(mark_count, mark_words);
        let live = self.allocated_bytes() - self.points.allocated_bytes() + stages_bytes;
        self.points.check(mark_words.max(mark_count), live.saturating_add(composed_bytes))?;
        let workspace = self.points.workspace.take();
        self.points.workspace = workspace.as_ref().map(|space| space.with_resident(live));
        let reserved = self.points.try_reserve_exact(mark_count, mark_words);
        self.points.workspace = workspace;
        reserved?;
        cursors.clear();
        cursors.extend(stages.iter().map(|stage| stage.points.cursor()));
        let mut write = |end, out: &mut Vec<f64>| {
            for (stage, cursor) in stages.iter().zip(&mut cursors) {
                let part = if end == len { stage.after.as_deref() }
                    else if end + 1 == len { stage.before.as_deref() }
                    else { cursor.seek(end) };
                let Some(part) = part else { return false; };
                out.extend_from_slice(part);
            }
            tail(end, out);
            true
        };
        for &end in self.marks.iter().take_while(|&&end| end < len.saturating_sub(1)) {
            self.points.try_capture_if(end, 0, |words| write(end, words))?;
        }
        for end in len.saturating_sub(1).max(1)..=len {
            // A stage without this terminal state leaves none to compose; its
            // tail is not reserved, so an unseeded stage allocates nothing.
            let state = if stages.iter().all(|stage| stage.terminal(end == len).is_some()) {
                let terminal_words = stages.iter().filter_map(|stage| stage.terminal(end == len))
                    .map(<[f64]>::len).fold(tail_words, usize::saturating_add);
                let mut out = self.points.alloc(terminal_words, self.allocated_bytes().saturating_add(stages_bytes))?;
                write(end, &mut out).then_some(out)
            } else {
                None
            };
            if end == len { self.after = state; } else { self.before = state; }
        }
        Ok(())
    }
}

impl StateSink for States {
    const CAPTURE: bool = true;
    fn workspace(&self) -> Option<AdmittedWorkspace> { self.workspace.clone() }
    fn resident_bytes(&self) -> u128 {
        self.allocated_bytes() + self.marks.capacity() as u128 * size_of::<usize>() as u128
    }

    fn with_resident<T>(&mut self, bytes: u128, run: impl FnOnce(&mut Self) -> T) -> T {
        let (workspace, points_workspace) = (self.workspace.take(), self.points.workspace.take());
        self.workspace = workspace.as_ref().map(|space| space.with_resident(bytes));
        self.points.workspace = points_workspace.as_ref().map(|space| space.with_resident(bytes));
        let value = run(self);
        self.workspace = workspace;
        self.points.workspace = points_workspace;
        value
    }

    fn output(&mut self, len: usize, fill: f64) -> Option<Vec<f64>> {
        match self.points.alloc(len, self.allocated_bytes()) {
            Ok(mut values) => {
                self.output_bytes = values.capacity() as u128 * 8;
                values.resize(len, fill);
                Some(values)
            }
            Err(error) => {
                self.fail(error);
                None
            }
        }
    }
    fn allocation_failed(&mut self, error: volas_core::VolasError) {
        self.fail(error);
    }
    fn marks(&self) -> &[usize] { &self.marks }
    fn reserve_points(&mut self, count: usize, words: usize) -> bool {
        if let Err(err) = self.points.try_reserve_exact(count, words) {
            self.fail(err);
            return false;
        }
        true
    }
    fn adopt_errors(&mut self, stages: &[&Self]) {
        if self.points.error().is_some() { return; }
        for stage in stages {
            if let Some(err) = stage.points.error() {
                self.fail(err.clone());
                return;
            }
        }
    }
    #[inline(always)]
    fn next_end(&self, start: usize, len: usize) -> usize {
        let terminal = if start < len { len - 1 } else { len };
        if self.next_capture >= start { return self.next_capture.min(terminal); }
        let cursor = if self.marks.get(self.next_mark).is_some_and(|&end| end >= start) { self.next_mark }
            else { self.marks.partition_point(|&end| end < start) };
        self.marks.get(cursor).copied().unwrap_or(terminal).min(terminal)
    }
    fn child(&self) -> Self {
        if let Some(err) = self.points.error() { return Self::failed(err.clone()); }
        let planned = if self.marks.is_empty() { 0 } else { self.points.max_words };
        try_copy_marks(&self.marks, 0, self.workspace.clone())
            .and_then(|marks| Self::try_with_ordered_marks(marks, planned, self.workspace.clone()))
            .unwrap_or_else(Self::failed)
    }
    fn shifted(&self, start: usize) -> Self {
        if let Some(err) = self.points.error() { return Self::failed(err.clone()); }
        let first = self.marks.partition_point(|&end| end <= start);
        let slice = &self.marks[first..];
        let planned = if slice.is_empty() { 0 } else { self.points.max_words };
        try_copy_marks(slice, start, self.workspace.clone())
            .and_then(|marks| Self::try_with_ordered_marks(marks, planned, self.workspace.clone()))
            .unwrap_or_else(Self::failed)
    }
    fn restore_offset(&mut self, start: usize) { self.points.restore_offset(start); }

    fn compose(&mut self, len: usize, stages: &[&Self], tail_words: usize, tail: impl Fn(usize, &mut Vec<f64>)) {
        self.adopt_errors(stages);
        if self.points.error().is_some() { return; }
        if let Err(err) = self.compose_checked(len, stages, tail_words, tail) {
            self.fail(err);
        }
    }
    #[inline(always)]
    fn record(&mut self, row: usize, len: usize, state: impl FnOnce(&mut Vec<f64>)) {
        let end = row + 1;
        // The common row does one comparison. Neither terminal bookkeeping nor
        // snapshot-vector bounds checks belong in the accumulating kernel loop.
        if end < self.next_capture { return; }
        self.record_at(end, len, 0, state);
    }
    #[inline(always)]
    fn record_sized(&mut self, row: usize, len: usize, width: usize, state: impl FnOnce(&mut Vec<f64>)) {
        let end = row + 1;
        if end < self.next_capture { return; }
        self.record_at(end, len, width, state);
    }
}

/// Values and the terminal states produced by one kernel pass.
pub struct KernelPass {
    /// Output values.
    pub values: Vec<f64>,
    /// Kernel state after the last row.
    pub after: Vec<f64>,
    /// Kernel state before the last row.
    pub before: Vec<f64>,
    /// Snapshots from the same kernel pass.
    pub points: KernelPoints,
}

impl KernelPass {
    /// Value and publication buffers still owned by this pass.
    pub fn allocated_bytes(&self) -> u128 {
        (self.values.capacity() as u128 + self.after.capacity() as u128 + self.before.capacity() as u128) * 8
            + self.points.allocated_bytes()
    }

    /// Run a batch kernel with state publication enabled. A kernel may decline before
    /// its warm-up; the continuation owner handles that short history normally.
    pub fn run(run: impl FnOnce(&mut States) -> Vec<f64>) -> Option<Self> {
        Self::run_marked(&[], run)
    }

    /// Run with selected snapshot row counts, without revisiting any kernel rows.
    pub fn run_marked(marks: &[usize], run: impl FnOnce(&mut States) -> Vec<f64>) -> Option<Self> {
        let planned = (volas_core::host_memory() as usize / 8).saturating_sub(marks.len().saturating_mul(3));
        Self::try_run_marked(marks, planned, run).ok().flatten()
    }

    /// Fallible marked pass: pre-admits `planned_words` of snapshot storage and
    /// propagates any memory error recorded during capture.
    pub fn try_run_marked(
        marks: &[usize],
        planned_words: usize,
        run: impl FnOnce(&mut States) -> Vec<f64>,
    ) -> volas_core::Result<Option<Self>> {
        Self::try_run_in(marks, planned_words, None, run)
    }

    /// Run a marked pass drawing storage from its directive's admitted workspace.
    pub fn try_run_in(
        marks: &[usize],
        planned_words: usize,
        workspace: Option<AdmittedWorkspace>,
        run: impl FnOnce(&mut States) -> Vec<f64>,
    ) -> volas_core::Result<Option<Self>> {
        let requested = try_copy_marks(marks, 0, workspace.clone())?;
        let workspace = workspace.as_ref().map(|space| space.with_resident(size_of_val(marks) as u128));
        let mut states = States::try_with_workspace(requested, planned_words, workspace)?;
        let values = run(&mut states);
        states.take_error()?;
        let (Some(after), Some(before)) = (states.after, states.before) else {
            return Ok(None);
        };
        Ok(Some(Self { values, after, before, points: states.points }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_value_only_sink_has_no_capture_workspace() {
        let mut sink = ();
        assert!(sink.workspace().is_none());
        sink.allocation_failed(volas_core::VolasError::Memory("unused capture workspace".into()));
        assert_eq!(sink.output(2, -1.0).unwrap(), [-1.0, -1.0]);
    }

    #[test]
    fn a_shifted_capture_removes_marks_before_its_prefix() {
        let sink = States::try_with_marks(vec![2, 5, 7], 3).unwrap();
        let mut shifted = sink.shifted(3);
        assert_eq!(shifted.marks(), &[2, 4]);
        shifted.record_sized(1, 6, 1, |state| state.push(-0.0));
        shifted.restore_offset(3);
        assert_eq!(shifted.points.at(5).unwrap()[0].to_bits(), (-0.0f64).to_bits());
        assert!(sink.points.is_empty());
    }

    #[test]
    fn a_publication_that_exceeds_its_reserved_words_leaves_no_snapshot() {
        let mut points = KernelPoints::try_with_budget(1, 1).unwrap();
        assert!(matches!(points.try_capture(1, 1, |words| words.extend([1.0, 2.0])), Err(volas_core::VolasError::Memory(_))));
        assert!(points.is_empty());
        points.try_capture(2, 1, |words| words.push(-0.0)).unwrap();
        let [(end, words)] = points.iter().collect::<Vec<_>>().try_into().unwrap();
        assert_eq!(end, 2);
        assert_eq!(words[0].to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn nested_stage_allocation_errors_reach_the_root_capture() {
        use crate::raw::indicators::MaStage;
        use volas_core::materialization::{MaterializationPlan, MemoryBudget};

        let prices = [1.0, 2.0, f64::NAN, 3.0, 4.0, 5.0, 6.0];
        let stage = MaStage::ema(2);
        for (bytes, marks, planned) in [(8, vec![], 0), (256, vec![5], stage.state_len())] {
            let mut plan = MaterializationPlan::new("recursive stage test", prices.len());
            let slot = plan.push_workspace(0, bytes);
            let mut budget = MemoryBudget::with_cap(Some(bytes as u64));
            let mut admitted = plan.admit(&mut budget).unwrap();
            let storage = admitted.workspace(slot).unwrap();
            admitted.finish();
            let mut states = States::try_with_workspace(marks, planned, Some(storage)).unwrap();
            assert!(stage.pass(&prices, 0, &mut states).is_none());
            assert!(matches!(states.take_error(), Err(volas_core::VolasError::Memory(_))));
            assert!(states.after.is_none() && states.before.is_none());
        }
    }

    #[test]
    fn an_unseeded_smoother_does_not_publish_terminal_states() {
        use crate::raw::indicators::ema_pass;
        for (data, period) in [(vec![], 3), (vec![f64::NAN; 4], 2), (vec![1.0, 2.0], 3), (vec![1.0, 2.0], 0)] {
            let mut states = States::default();
            let values = ema_pass(&data, period, &mut states);
            assert_eq!(values.len(), data.len());
            assert!(values.iter().all(|v| v.is_nan()));
            assert!(states.after.is_none() && states.before.is_none());
        }
        // A seed on the final row has no preceding seeded terminal state; the
        // continuation owner must retain its partial seed through the warm path.
        assert!(KernelPass::run(|states| ema_pass(&[1.0, 2.0, 3.0], 3, states)).is_none());
    }

    #[test]
    fn a_composition_waits_for_every_component_state() {
        use crate::raw::indicators::{bbi, bbi_pass, bbi_state};
        for n in [10, 21] {
            let data: Vec<_> = (0..n).map(|i| i as f64 / 7.0).collect();
            let pass = KernelPass::run(|s| bbi_pass(&data, 2, 3, 4, 20, 13, s));
            if n < 20 {
                assert!(pass.is_none());
            } else {
                let pass = pass.unwrap();
                for (a, b) in pass.values.iter().zip(bbi(&data, 2, 3, 4, 20, 13)) {
                    assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan());
                }
                assert_eq!(pass.after, bbi_state(&data, 2, 3, 4, 20, 13).unwrap());
                assert_eq!(pass.before, bbi_state(&data[..n - 1], 2, 3, 4, 20, 13).unwrap());
            }
        }
    }
}

#[cfg(test)]
mod snapshot_tests {
    use super::*;

    #[test]
    fn captured_sma_matches_value_only_at_dynamic_window_edges() {
        use crate::raw::kernels::{sma, sma_pass};
        for n in [0, 1, 40, 1100] {
            for mode in ["clean", "leading", "interior", "infinite"] {
                let data: Vec<_> = (0..n).map(|i| {
                    if mode == "leading" && i < 23 || mode == "interior" && i % 19 == 0 { f64::NAN }
                    else if mode == "infinite" && i == 25 { f64::INFINITY }
                    else { 100.0 + (i as f64 * 0.7).sin() }
                }).collect();
                for origin in [0, 17] {
                    for period in [0, 1, 20, 1000, n + 1].map(std::hint::black_box) {
                        let marks: Vec<_> = (16..n).step_by(16).collect();
                        let mut states = States::with_marks(marks);
                        let actual = sma_pass(&data, period, origin, &mut states);
                        let expected = sma(&data, period, origin);
                        assert_eq!(actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{mode}, n{n}, period{period}, origin{origin}");
                    }
                }
            }
        }
    }

    #[test]
    fn captured_seeded_smoothing_preserves_sampled_rows_and_states() {
        use crate::raw::indicators::SmoothingCodec;
        for mode in ["clean", "leading", "interior", "infinite"] {
            let data: Vec<_> = (0..2200).map(|i| {
                if mode == "leading" && i < 46 || mode == "interior" && i % 19 == 0 { f64::NAN }
                else if mode == "infinite" && i == 50 { f64::INFINITY }
                else { 100.0 + (i as f64 * 0.7).sin() }
            }).collect();
            for view in [data.clone(), data.iter().step_by(2).copied().collect(), data.iter().rev().step_by(2).copied().collect()] {
                for period in [0, 1, 20, 1000, 3000].map(std::hint::black_box) {
                    for wilder in [false, true] {
                        let codec = if wilder { SmoothingCodec::wilder(period) } else { SmoothingCodec::ema(period) };
                        let marks: Vec<_> = (16..view.len()).step_by(16).collect();
                        let mut states = States::with_marks(marks);
                        let actual = codec.pass(&view, &mut states);
                        let expected = codec.pass(&view, &mut ());
                        assert_eq!(actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{mode}, period{period}, wilder{wilder}, length{}", view.len());
                        for (end, words) in states.points.iter() {
                            assert_eq!(codec.restore::<false>(words).unwrap().value().to_bits(), expected[end - 1].to_bits());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn captured_crsi_matches_value_only_for_rank_and_seed_edges() {
        use crate::raw::indicators::{crsi, crsi_pass};
        for n in [0, 1, 1200] {
            for mode in ["clean", "leading", "interior", "infinite"] {
                let data: Vec<_> = (0..n).map(|i| {
                    if mode == "leading" && i < 23 || mode == "interior" && i % 19 == 0 { f64::NAN }
                    else if mode == "infinite" && i == 25 { f64::INFINITY }
                    else { 100.0 + (i as f64 * 0.7).sin() }
                }).collect();
                for (rsi, streak) in [(0, 0), (1, 1), (3, 2), (1000, 1000)] {
                    for rank in [0, 1, 100, 1000, n + 1].map(std::hint::black_box) {
                        let marks = vec![16, 512, 1024];
                        let mut states = States::with_marks(marks);
                        let actual = crsi_pass(&data, rsi, streak, rank, &mut states);
                        let expected = crsi(&data, rsi, streak, rank);
                        assert_eq!(actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{mode}, n{n}, rsi{rsi}, streak{streak}, rank{rank}");
                    }
                }
            }
        }
    }

    #[test]
    fn publication_arena_keeps_opaque_words_and_discards_partial_compositions() {
        let mut points = KernelPoints::try_with_budget(3, 8).unwrap();
        assert!(points.is_empty());
        points.try_capture(512, 2, |out| out.extend_from_slice(&[1.0, f64::NAN])).unwrap();
        points.try_capture_if(1024, 1, |out| { out.push(99.0); false }).unwrap();
        points.try_capture(1536, 3, |out| out.extend_from_slice(&[2.0, 3.0, 4.0])).unwrap();
        assert_eq!(points.len(), 2);
        assert!(!points.is_empty());
        assert_eq!(points.words_len(), 5);
        assert_eq!(points.iter().map(|(end, _)| end).collect::<Vec<_>>(), vec![512, 1536]);
        assert!(points.at(512).unwrap()[1].is_nan());
        assert_eq!(points.at(1024), None);
        assert_eq!(points.at(1536), Some(&[2.0, 3.0, 4.0][..]));
        let mut cursor = points.cursor();
        assert_eq!(cursor.seek(0), None);
        assert!(cursor.seek(512).unwrap()[1].is_nan());
        assert!(cursor.seek(512).unwrap()[1].is_nan());
        assert_eq!(cursor.seek(1024), None);
        assert_eq!(cursor.seek(1536), Some(&[2.0, 3.0, 4.0][..]));
        assert_eq!(cursor.seek(1537), None);
        assert_eq!(cursor.seek(2000), None);
        points.restore_offset(17);
        points.try_transform(7, |_, state, out| { out.extend_from_slice(state); out.push(5.0); true }).unwrap();
        assert_eq!(points.at(1553), Some(&[2.0, 3.0, 4.0, 5.0][..]));
    }

    #[test]
    fn kernel_snapshot_admission_refuses_over_host_reservations_and_propagates_errors() {
        let over_words = usize::try_from(volas_core::host_memory() / 8).unwrap() + 1;
        assert!(matches!(
            KernelPoints::try_with_budget(1, over_words),
            Err(volas_core::VolasError::Memory(msg)) if msg.contains("physical memory")
        ));
        let mut points = KernelPoints::default();
        points.try_reserve_exact(2, 4).unwrap();
        assert!(matches!(
            points.try_reserve_exact(1, over_words),
            Err(volas_core::VolasError::Memory(_))
        ));
        let mut rows_only_grow = KernelPoints::try_with_budget(1, 4).unwrap();
        rows_only_grow.rows = Vec::new();
        rows_only_grow.try_capture(1, 1, |out| out.push(1.0)).unwrap();
        assert!(matches!(
            points.try_capture(1, over_words, |_| {}),
            Err(volas_core::VolasError::Memory(_))
        ));
        points.try_capture(1, 1, |out| out.push(1.0)).unwrap();
        assert!(matches!(
            points.try_transform(over_words, |_, _, _| true),
            Err(volas_core::VolasError::Memory(_))
        ));
        // A deferred error on States stops further recording, propagates across child/shifted/compose,
        // and surfaces through KernelPass::try_run_marked.
        let mut terminal_fail = States::with_marks(vec![1]);
        terminal_fail.record_sized(0, 1, over_words, |_| {});
        assert!(matches!(terminal_fail.take_error(), Err(volas_core::VolasError::Memory(_))));

        let mut mark_fail = States::with_marks(vec![1]);
        mark_fail.record_sized(0, 5, over_words, |_| {});
        assert!(mark_fail.child().take_error().is_err());
        assert!(mark_fail.shifted(0).take_error().is_err());

        let mut composed = States::with_marks(vec![1]);
        composed.compose(5, &[&mark_fail], 0, |_, _| {});
        assert!(composed.take_error().is_err());

        let mut ok_stage = States::with_marks(vec![1]);
        ok_stage.record(0, 5, |out| out.push(1.0));
        ok_stage.record(3, 5, |out| out.push(4.0));
        ok_stage.record(4, 5, |out| out.push(5.0));
        let mut over_tail = States::with_marks(vec![1]);
        over_tail.compose(5, &[&ok_stage], over_words, |_, _| {});
        assert!(matches!(over_tail.take_error(), Err(volas_core::VolasError::Memory(_))));
        let mut already_failed = States::default();
        already_failed.fail(volas_core::VolasError::Memory("first".into()));
        already_failed.adopt_errors(&[&mark_fail]);
        assert_eq!(already_failed.take_error().unwrap_err(), volas_core::VolasError::Memory("first".into()));

        let err = KernelPass::try_run_marked(&[1], over_words, |_| Vec::new()).err().unwrap();
        assert!(matches!(err, volas_core::VolasError::Memory(_)));
        let err = KernelPass::try_run_marked(&[1], 1, |s| {
            assert!(!s.reserve_points(1, over_words));
            Vec::new()
        })
        .err()
        .unwrap();
        assert!(matches!(err, volas_core::VolasError::Memory(_)));
        let mut nop = ();
        assert!(nop.reserve_points(1, 1));
        nop.adopt_errors(&[&()]);
        nop.record_sized(0, 1, 1, |_| {});
    }
}

#[cfg(test)]
mod schedule_tests {
    use super::*;

    #[test]
    fn spans_publish_requested_rows_and_terminal_states_after_a_warmup_prefix() {
        let mut values_only = ();
        for len in [0, 1, 9] {
            assert_eq!(values_only.next_end(1, len), len);
            assert!(values_only.marks().is_empty());
            let mut published = false;
            values_only.record(0, len, |_| published = true);
            assert!(!published);
        }
        let mut states = States::with_marks(vec![3, 7]);
        let mut from = 6;
        while from < 9 {
            let end = states.next_end(from + 1, 9);
            assert!(end > from);
            states.record(end - 1, 9, |out| out.push(end as f64));
            from = end;
        }
        assert_eq!(states.points.at(3), None);
        assert_eq!(states.points.at(7), Some(&[7.0][..]));
        assert_eq!(states.before.as_deref(), Some(&[8.0][..]));
        assert_eq!(states.after.as_deref(), Some(&[9.0][..]));
    }

    #[test]
    fn every_span_ends_between_its_start_and_the_input_end() {
        let marks: [Vec<usize>; 5] = [vec![], vec![1], vec![3, 7, 39], (1..45).collect(), vec![0, 5, 5, 100]];
        for len in 0..41 {
            for start in 0..=len {
                assert_eq!(().next_end(start, len), len);
            }
            for marks in &marks {
                for start in 0..=len {
                    let end = States::with_marks(marks.clone()).next_end(start, len);
                    assert!((start..=len).contains(&end), "len{len} start{start} {marks:?}");
                }
                let mut states = States::with_marks(marks.clone());
                let mut from = 0;
                while from < len {
                    let end = states.next_end(from + 1, len);
                    assert!((from + 1..=len).contains(&end), "len{len} from{from} {marks:?}");
                    states.record(end - 1, len, |out| out.push(end as f64));
                    from = end;
                }
            }
        }
    }
}

#[cfg(test)]
mod publication_cost;
