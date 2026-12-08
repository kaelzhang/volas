//! What a command reads: its input series, resolved when its arm asks for them,
//! converted once and remembered.
//!
//! A command's arm reads each input through [`Operands`]. The first read of a slot
//! resolves it — a frame column (with its remembered all-finite fact) or an evaluated `@`
//! operand — converts it to `f64` once (a float64 frame column is borrowed, never
//! copied), and records it, so the record is exactly the columns the command read: the
//! missing-row rule (`crate::complete`) decides from it, and reruns the arm over the
//! complete rows of those same columns, without a second lookup, evaluation or
//! conversion. A boolean operand records its numeric values too (bool as `1` / `0`,
//! NA as NaN), converting to truths only when handed to its boolean kernel.
//!
//! `Operands` is the one owner of the kernels' shared precondition — every series a
//! command's arm receives has the same length: the frame's height, the rows of the
//! window it reads, or in a rerun the number of complete rows. Each input is checked
//! against that length as it is handed out, so a mismatch is an error, never an
//! out-of-bounds read in a kernel. A read that fails (an absent column, an operand that
//! does not evaluate, an input outside the `f64` domain) is remembered: the record then
//! lacks that input, so the rule never reruns the arm without it — the arm's own
//! result, that error, is the answer. While probing ([`Operands::probe`]) every input
//! is handed out empty — all of them, so they still share one length (0) — and a rerun
//! reading a slot the first run did not record is an internal error, never an input.
//!
//! It also owns what reading costs. A one-row continuation of a cached column reads a
//! trailing window of the frame instead of the whole of it ([`Operands::window`]): only
//! the window's rows of a non-float64 column are converted, and an `@` expression
//! operand is evaluated over the window alone — so a live refresh costs the window, not
//! the frame's height. The window's rows keep their absolute positions (its origin), so
//! a kernel continues over them exactly as over the frame.

use std::borrow::Cow;
use std::cell::{Cell, OnceCell};
use std::rc::Rc;

use volas_core::missing::{self as input, InputFact};
use volas_core::materialization::AdmittedWorkspace;
use volas_compute::missing::{CompleteRows, Input};
use volas_core::{Column, ColumnView, DataFrame, Result, VolasError};

use crate::exec::{evaluate_node, indicator_f64_values, operand, require_numeric};
use crate::types::{BoundNode, Node, Number};

/// How many input slots a command can read (every command reads at most five; an arm
/// reading past this is a bug, caught by every command's test).
pub(crate) const SLOTS: usize = 8;

/// One input a command read, converted to `f64` once.
pub(crate) struct Read<'a> {
    /// The values (borrowed from a float64 frame column).
    values: Cow<'a, [f64]>,
    literal: Option<(u64, Rc<Vec<f64>>)>,
    /// The frame column read whole, which remembers its numeric input fact.
    column: Option<&'a Column>,
    /// This pass's fact. A mutable borrowed column cannot remember across calls;
    /// this read's values stay fixed for its pass, so admission can be reused here.
    known_input: Cell<Option<InputFact>>,
}

impl<'a> Read<'a> {
    /// A prepared operand and any fact already established for its rows.
    pub(crate) fn prepared(values: Cow<'a, [f64]>, fact: Option<InputFact>) -> Self {
        Self { values, literal: None, column: None, known_input: Cell::new(fact) }
    }

    /// The values as `f64`.
    pub(crate) fn view(&self) -> &[f64] {
        self.literal.as_ref().map_or(self.values.as_ref(), |(_, values)| values.as_slice())
    }

    /// The input fact — remembered in the column when this is its whole range.
    pub(crate) fn input_fact(&self) -> InputFact {
        if let Some(fact) = self.known_input.get() { return fact; }
        let fact = match self.column {
            Some(c) => c.input_fact(),
            None => input::input_fact(self.view()),
        };
        self.known_input.set(Some(fact));
        fact
    }

    /// The input fact already known, without a scan.
    pub(crate) fn known_input_fact(&self) -> Option<InputFact> {
        self.known_input.get().or_else(|| self.column.and_then(Column::known_input_fact))
    }

    pub(crate) fn has_nonfinite(&self) -> bool {
        self.input_fact() == InputFact::NonFinite
    }

    pub(crate) fn known_has_nonfinite(&self) -> Option<bool> {
        self.known_input_fact().map(|fact| fact == InputFact::NonFinite)
    }
}

/// The values of `col`'s rows `[start, end)` as `f64` — borrowed for a float64 column;
/// any other is converted over those rows only.
fn convert<'a>(frame: Frame<'_>, col: &'a Column, start: usize, end: usize) -> Result<Cow<'a, [f64]>> {
    if let Some(v) = col.as_f64() {
        return Ok(Cow::Borrowed(&v[start..end]));
    }
    if (start, end) == (0, col.len()) {
        return Ok(Cow::Owned(indicator_f64_values(frame, col)?));
    }
    let rows = col.slice(start, end)?;
    Ok(Cow::Owned(indicator_f64_values(frame, &rows)?))
}

/// A read-only frame and the chain outputs available for the same rows. Slicing
/// the data keeps slot coordinates relative to the original output columns.
#[derive(Clone, Copy)]
pub(crate) struct Frame<'a> {
    data: &'a DataFrame,
    slots: &'a [Column],
    offset: usize,
    storage: Option<&'a AdmittedWorkspace>,
    resident: u128,
}

impl<'a> From<&'a DataFrame> for Frame<'a> {
    fn from(data: &'a DataFrame) -> Self {
        Self::with_slots(data, &[])
    }
}

impl std::ops::Deref for Frame<'_> {
    type Target = DataFrame;

    fn deref(&self) -> &DataFrame {
        self.data
    }
}

impl<'a> Frame<'a> {
    pub(crate) fn with_slots(data: &'a DataFrame, slots: &'a [Column]) -> Self {
        Self { data, slots, offset: 0, storage: None, resident: 0 }
    }

    pub(crate) fn with_storage<'b>(self, storage: Option<&'b AdmittedWorkspace>) -> Frame<'b>
    where 'a: 'b {
        Frame { data: self.data, slots: self.slots, offset: self.offset, storage, resident: 0 }
    }

    pub(crate) fn inherit_storage<'b>(self, source: Frame<'b>) -> Frame<'b>
    where 'a: 'b {
        self.with_storage(source.storage).with_resident(source.resident)
    }

    pub(crate) fn with_fallback_storage<'b>(self, storage: Option<&'b AdmittedWorkspace>) -> Frame<'b>
    where 'a: 'b {
        if self.storage.is_some() { self } else { self.with_storage(storage) }
    }

    pub(crate) fn storage(self) -> Option<AdmittedWorkspace> {
        self.storage.map(|storage| storage.with_resident(self.resident))
    }

    pub(crate) fn with_resident(mut self, bytes: u128) -> Self {
        self.resident = self.resident.saturating_add(bytes);
        self
    }

    pub(crate) fn alloc<T>(self, count: usize, role: &'static str, live_bytes: u128) -> Result<Vec<T>> {
        match self.storage() {
            Some(workspace) => workspace.alloc_vec(count, live_bytes),
            None => {
                if live_bytes != 0 {
                    volas_core::admit_bytes(count, live_bytes.saturating_add(count as u128 * size_of::<T>() as u128), role)?;
                }
                volas_core::reserve_rows(count, role)
            }
        }
    }

    pub(crate) fn repeat<T: Copy>(self, value: T, count: usize, role: &'static str, live_bytes: u128) -> Result<Vec<T>> {
        let mut values = self.alloc(count, role, live_bytes)?;
        values.resize(count, value);
        Ok(values)
    }

    pub(crate) fn reserve<T>(self, values: &mut Vec<T>, additional: usize, role: &'static str, live_bytes: u128) -> Result<()> {
        match self.storage() {
            Some(workspace) => workspace.reserve(values, additional, live_bytes),
            None => {
                let count = values.len().saturating_add(additional);
                let bytes = count.max(values.capacity()) as u128 * size_of::<T>() as u128;
                volas_core::admit_bytes(count, live_bytes.saturating_add(bytes), role)?;
                volas_core::reserve_row_storage(additional, role, |n| values.try_reserve_exact(n))
            }
        }
    }

    pub(crate) fn complete_rows(self, inputs: &[Input]) -> Result<CompleteRows> {
        match self.storage() {
            Some(workspace) => CompleteRows::try_of(inputs, workspace),
            None => Ok(CompleteRows::of(inputs)),
        }
    }

    pub(crate) fn gather<'b>(self, rows: &CompleteRows, values: &'b [f64]) -> Result<Cow<'b, [f64]>> {
        match self.storage() {
            Some(workspace) => rows.try_gather(values, workspace),
            None => Ok(rows.gather(values)),
        }
    }

    pub(crate) fn scatter(self, rows: &CompleteRows, n: usize, values: Vec<f64>) -> Result<Vec<f64>> {
        match self.storage() {
            Some(workspace) => rows.try_scatter(n, values, workspace),
            None => Ok(rows.scatter(n, values)),
        }
    }

    pub(crate) fn sliced<'b>(self, data: &'b DataFrame) -> Frame<'b>
    where
        'a: 'b,
    {
        Frame { data, slots: self.slots, offset: self.offset + (data.origin() - self.data.origin()), storage: self.storage, resident: self.resident }
    }

    pub(crate) fn slot(self, slot: usize) -> (&'a Column, usize) {
        (&self.slots[slot], self.offset)
    }

    pub(crate) fn try_slot(self, slot: usize) -> Option<(&'a Column, usize)> {
        Some((self.slots.get(slot)?, self.offset))
    }

    pub(crate) fn data(self) -> &'a DataFrame { self.data }
}

/// The operands a command's arm reads (see the module docs).
pub(crate) struct Operands<'a> {
    df: Frame<'a>,
    series: &'a [BoundNode],
    reads: [OnceCell<Read<'a>>; SLOTS],
    /// The first frame row read: `0`, or the start of a trailing window.
    start: usize,
    absolute_origin: Option<usize>,
    /// The row after the last frame row read: the frame's height, or an earlier end.
    end: usize,
    /// The window's rows as a frame, built for evaluating an `@` operand over them.
    window: OnceCell<DataFrame>,
    /// The length of every input handed to the arm: the rows read, or the number of
    /// complete rows a rerun reads.
    len: usize,
    /// Rows to read instead of the frame: each slot's complete rows (the rerun).
    over: bool,
    borrowed: Option<[Option<&'a [f64]>; SLOTS]>,
    /// Stop at a frame column known to hold a missing input (the arm's result would be thrown
    /// away; the record is what matters).
    stop_on_missing: bool,
    /// Hand every input over empty: complete the record without computing.
    probing: Cell<bool>,
    /// Common fact for every input handed out so far, once established.
    input: Cell<Option<InputFact>>,
    /// An input read was a frame column known to hold a missing input.
    missing: Cell<bool>,
    /// The first read error: the record lacks that input and callers can propagate it unchanged.
    error: OnceCell<VolasError>,
}

impl<'a> Operands<'a> {
    /// Place prepared carried rows at their original absolute positions.
    pub(crate) fn with_origin(mut self, origin: usize) -> Self { self.absolute_origin = Some(origin); self }

    /// Read the frame's columns and the `@` operands evaluated over it.
    pub(crate) fn new(df: impl Into<Frame<'a>>, series: &'a [BoundNode]) -> Self {
        let df = df.into();
        Operands::rows(df, series, 0, df.height())
    }

    /// Read only the frame's rows from `start` on (each keeping its absolute position).
    pub(crate) fn window(df: impl Into<Frame<'a>>, series: &'a [BoundNode], start: usize) -> Self {
        let df = df.into();
        Operands::rows(df, series, start, df.height())
    }

    /// Read only the frame's rows `[start, end)` (each keeping its absolute position):
    /// the columns' rows there, and the `@` operands evaluated over them. The arm sees
    /// row `start` as its row 0 (see the module docs).
    pub(crate) fn rows(df: impl Into<Frame<'a>>, series: &'a [BoundNode], start: usize, end: usize) -> Self {
        let df = df.into();
        let end = end.min(df.height());
        let start = start.min(end);
        Operands {
            df,
            series,
            reads: Default::default(),
            start,
            absolute_origin: None,
            end,
            window: OnceCell::new(),
            len: end - start,
            over: false,
            borrowed: None,
            stop_on_missing: false,
            probing: Cell::new(false),
            input: Cell::new(Some(InputFact::WithinBand)),
            missing: Cell::new(false),
            error: OnceCell::new(),
        }
    }

    /// As [`rows`](Self::rows) over the rows `[0, end)`, stopping the arm at the first
    /// frame column known to hold a missing input (see [`missing`](Self::missing)).
    pub(crate) fn stopping(df: impl Into<Frame<'a>>, series: &'a [BoundNode], end: usize) -> Self {
        Operands {
            stop_on_missing: true,
            ..Operands::rows(df, series, 0, end)
        }
    }

    /// Read `views[slot]` for each slot instead (the complete rows of the inputs: each
    /// as long as the first) of the frame's rows from `start` on.
    pub(crate) fn over(
        df: impl Into<Frame<'a>>,
        series: &'a [BoundNode],
        start: usize,
        inputs: impl IntoIterator<Item = Option<Read<'a>>>,
    ) -> Self {
        let mut inputs = inputs.into_iter().enumerate().filter_map(|(slot, read)| read.map(|read| (slot, read))).peekable();
        let len = inputs.peek().map_or(0, |(_, read)| read.view().len());
        let mut ops = Operands { len, over: true, ..Operands::window(df, series, start) };
        for (slot, read) in inputs {
            ops.reads[slot] = OnceCell::from(read);
        }
        ops
    }

    /// Prepared input slots for a scalar plan step, borrowed from reusable scratch.
    pub(crate) fn borrowed(df: impl Into<Frame<'a>>, series: &'a [BoundNode], start: usize, views: [Option<&'a [f64]>; SLOTS]) -> Self {
        Self {
            len: views.iter().flatten().next().map_or(0, |v| v.len()),
            borrowed: Some(views),
            input: Cell::new(None),
            ..Self::window(df, series, start)
        }
    }

    /// Whether this reads every row of the frame.
    fn whole(&self) -> bool {
        (self.start, self.end) == (0, self.df.height())
    }

    /// The length of every input handed to the arm.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn account_resident(&mut self, bytes: u128) {
        self.df = self.df.with_resident(bytes);
    }

    pub(crate) fn frame(&self) -> Frame<'a> {
        let mut resident = 0;
        for (slot, read) in self.reads() {
            if let Cow::Owned(values) = &read.values {
                resident += values.capacity() as u128 * 8;
            } else if let Some((bits, values)) = &read.literal {
                if !self.reads().take_while(|(index, _)| *index < slot)
                    .any(|(_, previous)| previous.literal.as_ref().is_some_and(|(key, _)| key == bits))
                {
                    resident += values.capacity() as u128 * 8;
                }
            }
        }
        self.df.with_resident(resident)
    }

    /// The first frame row this reads (`0` unless it reads a trailing window).
    pub(crate) fn start(&self) -> usize {
        self.start
    }

    /// The absolute position of the row the arm sees as row 0 (`DataFrame::origin`,
    /// plus a window's start): where a sliding-window kernel re-anchors its running sums.
    pub(crate) fn origin(&self) -> usize {
        self.absolute_origin.unwrap_or(self.df.origin() + self.start)
    }

    /// First row of an operand that belongs to the original history. A re-evaluated
    /// expression must warm up on a truncated frame. Raw columns and carried rows
    /// already contain their original values, including any genuine warm-up NaNs.
    pub(crate) fn first_real_row(&self, slot: usize, since: usize) -> usize {
        if self.over { return 0; }
        crate::lookback::first_real_row(self.origin(), since, || {
            operand(self.series, slot).map_or(0, crate::lookback::lookback_node)
        })
    }

    /// `Ok` when an input of `len` rows fits the others, `want` rows (see the module docs).
    fn fit(&self, slot: usize, len: usize, want: usize) -> Result<()> {
        if len == want {
            return Ok(());
        }
        Err(VolasError::Shape(format!(
            "series argument #{slot} has {len} rows where the command's other inputs have {want}"
        )))
    }

    /// The frame an `@` operand is evaluated over: the frame, or its window's rows.
    fn operand_frame(&self) -> Result<Frame<'_>> {
        if self.whole() {
            return Ok(self.df);
        }
        if let Some(window) = self.window.get() {
            return Ok(self.df.sliced(window));
        }
        let window = self.df.slice_data(self.start, self.end)?;
        let _ = self.window.set(window);
        Ok(self.df.sliced(self.window.get().expect("just initialized")))
    }

    /// The input at `slot`, resolved on its first read by `resolve`; a failed read is
    /// remembered.
    fn read(&self, slot: usize, resolve: impl FnOnce() -> Result<Read<'a>>) -> Result<&Read<'a>> {
        let cell = &self.reads[slot];
        if let Some(read) = cell.get() {
            self.fit(slot, read.view().len(), self.len)?;
            return Ok(read);
        }
        if self.over {
            return Err(VolasError::Value(format!("internal error: series argument #{slot} was not read before the rerun")));
        }
        let read = resolve().and_then(|r| self.fit(slot, r.view().len(), self.len).map(|()| r));
        let read = read.inspect_err(|err| { let _ = self.error.set(err.clone()); })?;
        Ok(cell.get_or_init(|| read))
    }

    /// A numeric input: the operand filling `slot`, else the frame column `default`.
    fn resolve(&self, slot: usize, default: &str) -> Result<Read<'a>> {
        match operand(self.series, slot) {
            Some(Node::Data(name)) => self.column_read(slot, name),
            Some(Node::Name(name)) if self.df.has_column(name) => self.column_read(slot, name),
            Some(Node::Command(cmd)) if let Some(output) = cmd.args.slot => {
                let (col, offset) = self.df.slot(output);
                self.read_column(col, offset + self.start, offset + self.end)
            },
            Some(Node::Scalar(number)) => {
                let value = match *number {
                    Number::Float(value) => value,
                    Number::Int(value) => {
                        if !volas_core::numeric::in_f64_domain(value) {
                            return Err(volas_core::numeric::outside_f64_domain(value, "an indicator input"));
                        }
                        value as f64
                    }
                };
                let key = value.to_bits();
                let existing = self.reads().find_map(|(_, read)| read.literal.as_ref()
                    .filter(|(bits, _)| *bits == key)
                    .map(|(_, values)| Rc::clone(values)));
                let values = match existing {
                    Some(values) => values,
                    None => Rc::new(self.frame().repeat(value, self.end - self.start, "literal operand values", 0)?),
                };
                let literal = Some((key, values));
                Ok(Read { literal, ..Read::prepared(Cow::Borrowed(&[]), None) })
            }
            Some(node) => {
                let col = evaluate_node(self.operand_frame()?.inherit_storage(self.frame()), node)?;
                let fact = col.known_input_fact();
                let values = if col.as_f64().is_some() {
                    col.into_f64_vec()?
                } else {
                    indicator_f64_values(self.frame().with_resident(col.storage_bytes()), &col)?
                };
                Ok(Read::prepared(Cow::Owned(values), fact))
            }
            None => self.column_read(slot, default),
        }
    }

    /// A bound data reference shares the default-column read path: borrow float64
    /// rows and retain the column's missing-value fact without evaluating a subtree.
    fn column_read(&self, slot: usize, name: &str) -> Result<Read<'a>> {
        let col = self.df.data().column(name)?;
        self.fit(slot, col.len(), self.df.height())?;
        self.read_column(col, self.start, self.end)
    }

    fn read_column(&self, col: &'a Column, start: usize, end: usize) -> Result<Read<'a>> {
        let values = convert(self.frame(), col, start, end)?;
        Ok(match (start, end) == (0, col.len()) {
            true => Read { values, literal: None, column: Some(col), known_input: Cell::new(None) },
            false => Read::prepared(values, col.known_input_fact().and_then(InputFact::subrange)),
        })
    }

    /// Hand `read` to the arm: empty while probing; note what is known of its NaNs.
    fn hand_out<'r>(&self, read: &'r Read<'a>) -> Result<Cow<'r, [f64]>> {
        if self.probing.get() {
            return Ok(Cow::Borrowed(&[]));
        }
        match read.known_input_fact() {
            Some(InputFact::WithinBand) => {}
            Some(InputFact::NonFinite) if self.stop_on_missing => {
                self.missing.set(true);
                return Err(VolasError::Value("an input holds a missing row".into()));
            }
            Some(InputFact::NonFinite) => self.input.set(Some(InputFact::NonFinite)),
            Some(fact @ (InputFact::Bounded | InputFact::Finite)) => {
                if self.input.get().is_some_and(|known| fact > known) { self.input.set(Some(fact)); }
            }
            None => {
                if self.input.get() != Some(InputFact::NonFinite) { self.input.set(None); }
            }
        }
        Ok(Cow::Borrowed(read.view()))
    }

    /// Input `slot` as `f64` (`default` names its column when no operand fills it).
    pub(crate) fn f64(&self, slot: usize, default: &str) -> Result<Cow<'_, [f64]>> {
        if let Some(views) = &self.borrowed {
            return views[slot].map(Cow::Borrowed).ok_or_else(|| VolasError::Value("unprepared input slot".into()));
        }
        let read = self.read(slot, || self.resolve(slot, default))?;
        self.hand_out(read)
    }

    /// A required operand at `slot` as `f64` (`bind` guarantees one is given:
    /// `beta` / `correl` / `mavp`'s second series).
    pub(crate) fn f64_required(&self, slot: usize) -> Result<Cow<'_, [f64]>> {
        self.f64(slot, "")
    }

    /// A boolean operand at `slot`, row by row: a bool reads its value, a number
    /// `x != 0`, and a missing cell is a missing truth. Recorded like any
    /// other input.
    pub(crate) fn bool(&self, slot: usize) -> Result<Vec<Option<bool>>> {
        let values = {
                let read = self.read(slot, || {
                    let node = operand(self.series, slot)
                        .ok_or_else(|| VolasError::Value("a boolean series argument is required".into()))?;
                    let col = evaluate_node(self.operand_frame()?.inherit_storage(self.frame()), node)?;
                    require_numeric(&col)?;
                    // Truth only distinguishes zero from nonzero, so even an int64
                    // outside the arithmetic f64 domain converts without losing truth.
                    let values = if let ColumnView::I64(v, valid) = col.view() {
                        v.iter().enumerate().map(|(i, &value)| {
                            if valid.is_valid(i) { f64::from(u8::from(value != 0)) } else { f64::NAN }
                        }).collect()
                    } else {
                        col.to_f64_vec()?
                    };
                    Ok(Read::prepared(Cow::Owned(values), col.known_input_fact()))
                })?;
                self.hand_out(read)?
        };
        Ok(values.iter().map(|&v| crate::element::Value::Float(v).truth()).collect())
    }

    /// Decide once from the input columns' remembered all-finite facts, scanning
    /// only unknown inputs through the missing owner.
    pub(crate) fn all_finite(&self) -> bool {
        self.clean() || self.input_fact().is_some_and(|fact| fact != InputFact::NonFinite)
    }

    /// The common numeric fact already recorded by these reads, without scanning.
    pub(crate) fn known_input_fact(&self) -> Option<InputFact> {
        if self.borrowed.is_some() { None } else { self.input.get() }
    }

    /// Whether the numeric band of the batch inputs is already decided, without scanning.
    pub(crate) fn input_band_hint(&self) -> Option<bool> {
        match self.known_input_fact() {
            Some(InputFact::WithinBand) => Some(true),
            Some(InputFact::Finite | InputFact::NonFinite) => Some(false),
            _ => None,
        }
    }

    /// The common guarantee of the recorded operands, learned through core.
    pub(crate) fn input_fact(&self) -> Option<InputFact> {
        if self.borrowed.is_some() { return None; }
        if self.probing.get() { return Some(InputFact::WithinBand); }
        if let Some(fact) = self.input.get() { return Some(fact); }
        let fact = self.reads().map(|(_, read)| read.input_fact()).max().unwrap_or(InputFact::WithinBand);
        self.input.set(Some(fact));
        Some(fact)
    }

    pub(crate) fn all_bounded(&self) -> bool {
        self.input_fact().is_some_and(InputFact::is_bounded)
    }

    /// Establish the common upper and nonzero lower bounds for a range flow.
    pub(crate) fn input_fact_with_floor(&self) -> Option<InputFact> {
        let fact = self.input_fact()?;
        if fact != InputFact::Bounded { return Some(fact); }
        let refined = self.reads().map(|(_, read)| match read.column {
            Some(column) => column.input_fact_with_floor(),
            None => read.input_fact().with_floor(read.view()),
        }).max().unwrap_or(InputFact::WithinBand);
        self.input.set(Some(refined));
        Some(refined)
    }

    /// Whether every input read is a frame column known to hold no missing input.
    pub(crate) fn clean(&self) -> bool {
        self.known_input_fact().is_some_and(|fact| fact != InputFact::NonFinite)
    }

    /// Whether the arm stopped at a frame column known to hold a missing input.
    pub(crate) fn missing(&self) -> bool {
        self.missing.get()
    }

    /// Whether a read failed, so the record lacks an input the arm reads: the arm's own
    /// result (that error) is the answer, never a rerun over the complete rows.
    pub(crate) fn failed(&self) -> bool {
        self.error.get().is_some()
    }

    /// Propagate the first read error recorded while probing or resolving operands.
    pub(crate) fn check_failed(&self) -> Result<()> {
        match self.error.get() {
            Some(err) => Err(err.clone()),
            None => Ok(()),
        }
    }

    /// Hand every further read over empty: rerunning the arm then completes the
    /// record of what it reads, at no computing cost.
    pub(crate) fn probe(&self) {
        self.probing.set(true);
    }

    pub(crate) fn probing(&self) -> bool {
        self.probing.get()
    }

    /// The inputs read, by slot.
    pub(crate) fn reads(&self) -> impl Iterator<Item = (usize, &Read<'a>)> {
        self.reads
            .iter()
            .enumerate()
            .filter_map(|(slot, cell)| cell.get().map(|r| (slot, r)))
    }
}

#[cfg(test)]
mod tests;
