//! Resolve typed operand columns for the rows a command reads.

use std::borrow::Cow;
use std::cell::OnceCell;

use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, DataFrame, IndicatorOptions, Result, VolasError};

use crate::exec::{evaluate_node, operand, require_numeric};
use crate::types::{BoundNode, Node};

pub(crate) const SLOTS: usize = 8;

/// A read-only frame and the chain outputs available for the same rows. Slicing
/// the data keeps slot coordinates relative to the original output columns.
#[derive(Clone, Copy)]
pub(crate) struct Frame<'a> {
    data: &'a DataFrame,
    proof: &'a DataFrame,
    slots: &'a [Column],
    offset: usize,
    storage: Option<&'a AdmittedWorkspace>,
    resident: u128,
    options: IndicatorOptions,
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
        Self { data, proof: data, slots, offset: 0, storage: None, resident: 0, options: IndicatorOptions::default() }
    }

    pub(crate) fn with_storage<'b>(self, storage: Option<&'b AdmittedWorkspace>) -> Frame<'b>
    where 'a: 'b {
        Frame { data: self.data, proof: self.proof, slots: self.slots, offset: self.offset, storage, resident: 0, options: self.options }
    }

    pub(crate) fn inherit_storage<'b>(self, source: Frame<'b>) -> Frame<'b>
    where 'a: 'b {
        self.with_storage(source.storage).with_resident(source.resident).with_options(source.options)
    }

    pub(crate) fn with_fallback_storage<'b>(self, storage: Option<&'b AdmittedWorkspace>) -> Frame<'b>
    where 'a: 'b {
        if self.storage.is_some() { self } else { self.with_storage(storage) }
    }

    pub(crate) fn with_options(mut self, options: IndicatorOptions) -> Self {
        self.options = options;
        self
    }

    pub(crate) fn options(self) -> IndicatorOptions {
        self.options
    }

    pub(crate) fn storage(self) -> Option<AdmittedWorkspace> {
        self.storage.map(|storage| storage.with_resident(self.resident))
    }

    pub(crate) fn resident(self) -> u128 { self.resident }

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

    pub(crate) fn sliced<'b>(self, data: &'b DataFrame) -> Frame<'b>
    where
        'a: 'b,
    {
        Frame { data, proof: self.proof, slots: self.slots, offset: self.offset + (data.origin() - self.data.origin()), storage: self.storage, resident: self.resident, options: self.options }
    }

    pub(crate) fn slot(self, slot: usize) -> (&'a Column, usize) {
        (&self.slots[slot], self.offset)
    }

    pub(crate) fn try_slot(self, slot: usize) -> Option<(&'a Column, usize)> {
        Some((self.slots.get(slot)?, self.offset))
    }

    pub(crate) fn data(self) -> &'a DataFrame { self.data }

    pub(crate) fn proof(self) -> &'a DataFrame { self.proof }

    pub(crate) fn with_proof(mut self, proof: &'a DataFrame) -> Self {
        self.proof = proof;
        self
    }
}

/// The columns of one bound command, restricted to its input range.
pub(crate) struct Operands<'a> {
    df: Frame<'a>,
    series: &'a [BoundNode],
    start: usize,
    end: usize,
    window: OnceCell<DataFrame>,
}

impl<'a> Operands<'a> {
    pub(crate) fn new(df: impl Into<Frame<'a>>, series: &'a [BoundNode]) -> Self {
        let df = df.into();
        Self::rows(df, series, 0, df.height())
    }

    pub(crate) fn rows(df: impl Into<Frame<'a>>, series: &'a [BoundNode], start: usize, end: usize) -> Self {
        let df = df.into();
        let end = end.min(df.height());
        Self { df, series, start: start.min(end), end, window: OnceCell::new() }
    }

    pub(crate) fn len(&self) -> usize {
        self.end - self.start
    }

    pub(crate) fn frame(&self) -> Frame<'a> {
        self.df
    }

    pub(crate) fn origin(&self) -> usize {
        self.df.origin() + self.start
    }

    fn whole(&self) -> bool {
        (self.start, self.end) == (0, self.df.height())
    }

    fn fit(&self, slot: usize, len: usize, want: usize) -> Result<()> {
        if len == want {
            return Ok(());
        }
        Err(VolasError::Shape(format!(
            "series argument #{slot} has {len} rows where the command's other inputs have {want}"
        )))
    }

    fn operand_frame<'b>(&'b self, budgeted: Frame<'b>) -> Result<Frame<'b>> {
        if self.whole() {
            return Ok(self.df.inherit_storage(budgeted));
        }
        if self.window.get().is_none() {
            let window = self.df.slice_data(self.start, self.end)?;
            let _ = self.window.set(window);
        }
        Ok(self.df.sliced(self.window.get().expect("operand range initialized")).inherit_storage(budgeted))
    }

    pub(crate) fn column(&self, slot: usize, default: &str) -> Result<Cow<'_, Column>> {
        self.column_in(slot, default, 0)
    }

    pub(crate) fn column_in(&self, slot: usize, default: &str, resident: u128) -> Result<Cow<'_, Column>> {
        let budgeted = self.df.with_resident(resident);
        let (input, start, end) = match operand(self.series, slot) {
            Some(Node::Data(name)) => (self.df.column(name)?, self.start, self.end),
            Some(Node::Name(name)) if self.df.has_column(name) => (self.df.column(name)?, self.start, self.end),
            Some(Node::Command(cmd)) if let Some(slot) = cmd.args.slot => {
                let (column, offset) = self.df.slot(slot);
                (column, offset + self.start, offset + self.end)
            }
            Some(node) => {
                let column = evaluate_node(self.operand_frame(budgeted)?, node)?;
                require_numeric(&column)?;
                self.fit(slot, column.len(), self.len())?;
                return Ok(Cow::Owned(column));
            }
            None if default.is_empty() => {
                return Err(VolasError::Value(format!("series argument #{slot} is required")));
            }
            None => (self.df.column(default)?, self.start, self.end),
        };
        require_numeric(input)?;
        if end > input.len() {
            return Err(VolasError::Shape(format!("series argument #{slot} does not cover the requested rows")));
        }
        if start == 0 && end == input.len() {
            return Ok(Cow::Borrowed(input));
        }
        if let Some(workspace) = budgeted.storage() {
            workspace.check(self.len(), input.slice_bytes(start, end))?;
        }
        input.slice(start, end).map(Cow::Owned)
    }
}
