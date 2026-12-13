//! Resolve typed operand columns for the rows a command reads.

use std::borrow::Cow;
use std::cell::OnceCell;

use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, DataFrame, MemoryBudget, Result, VolasError};
use volas_compute::IndicatorOptions;

use crate::exec::{evaluate_node, operand, require_numeric};
use crate::live::LiveFrame;
use crate::types::{BoundNode, Node, Number};

pub(crate) const SLOTS: usize = 8;

/// Error for a column a directive needs (explicit or default) that is absent from the frame.
pub(crate) fn missing_column(name: &str) -> VolasError {
    VolasError::Directive(VolasError::ColumnNotFound(name.into()).to_string())
}

/// Look up an input column a directive needs, mapping absence to `VolasError::Directive`.
pub(crate) fn input_column<'a>(df: &'a DataFrame, name: &str) -> Result<&'a Column> {
    df.column(name).map_err(|_| missing_column(name))
}

/// Earlier slot with the same typed literal, including the sign of float zero.
pub(crate) fn repeated_literal(series: &[BoundNode], slot: usize) -> Option<usize> {
    let Some(Node::Scalar(value)) = series.get(slot) else { return None; };
    series[..slot].iter().position(|node| match (value, node) {
        (Number::Int(a), Node::Scalar(Number::Int(b))) => a == b,
        (Number::Float(a), Node::Scalar(Number::Float(b))) => a.to_bits() == b.to_bits(),
        _ => false,
    })
}

/// A read-only frame and the chain outputs available for the same rows. Slicing
/// the data keeps slot coordinates relative to the original output columns.
#[derive(Clone, Copy)]
pub(crate) struct Frame<'a> {
    data: &'a DataFrame,
    origin: usize,
    proof: Option<&'a LiveFrame>,
    slots: &'a [Column],
    offset: usize,
    chain_stage: bool,
    storage: &'a AdmittedWorkspace,
    resident: u128,
    options: IndicatorOptions,
}

impl std::ops::Deref for Frame<'_> {
    type Target = DataFrame;

    fn deref(&self) -> &DataFrame {
        self.data
    }
}

impl<'a> Frame<'a> {
    pub(crate) fn new(data: &'a DataFrame, storage: &'a AdmittedWorkspace) -> Self {
        Self::with_slots(data, &[], storage)
    }

    pub(crate) fn live(live: &'a LiveFrame, storage: &'a AdmittedWorkspace) -> Self {
        Self {
            data: live.frame(),
            origin: live.origin(),
            proof: Some(live),
            slots: &[],
            offset: 0,
            chain_stage: false,
            storage,
            resident: 0,
            options: IndicatorOptions::default(),
        }
    }

    pub(crate) fn with_slots(data: &'a DataFrame, slots: &'a [Column], storage: &'a AdmittedWorkspace) -> Self {
        Self { data, origin: 0, proof: None, slots, offset: 0, chain_stage: false, storage, resident: 0, options: IndicatorOptions::default() }
    }

    pub(crate) fn with_storage<'b>(self, storage: &'b AdmittedWorkspace) -> Frame<'b>
    where 'a: 'b {
        Frame { data: self.data, origin: self.origin, proof: self.proof, slots: self.slots, offset: self.offset, chain_stage: self.chain_stage, storage, resident: 0, options: self.options }
    }

    pub(crate) fn inherit_storage<'b>(self, source: Frame<'b>) -> Frame<'b>
    where 'a: 'b {
        self.with_storage(source.storage).with_resident(source.resident).with_options(source.options)
    }

    pub(crate) fn with_options(mut self, options: IndicatorOptions) -> Self {
        self.options = options;
        self
    }

    pub(crate) fn options(self) -> IndicatorOptions {
        self.options
    }

    pub(crate) fn storage(self) -> AdmittedWorkspace {
        self.storage.with_resident(self.resident)
    }

    pub(crate) fn storage_ref(self) -> &'a AdmittedWorkspace {
        self.storage
    }

    /// Single workspace -> sub-budget delegation owned by core materialization.
    pub(crate) fn sub_budget(self, count: usize) -> Result<MemoryBudget> {
        self.storage.sub_budget(count, self.resident)
    }

    pub(crate) fn resident(self) -> u128 { self.resident }

    pub(crate) fn with_resident(mut self, bytes: u128) -> Self {
        self.resident = self.resident.saturating_add(bytes);
        self
    }

    pub(crate) fn alloc<T>(self, count: usize, _role: &'static str, live_bytes: u128) -> Result<Vec<T>> {
        self.storage().alloc_vec(count, live_bytes)
    }

    pub(crate) fn repeat<T: Copy>(self, value: T, count: usize, role: &'static str, live_bytes: u128) -> Result<Vec<T>> {
        let mut values = self.alloc(count, role, live_bytes)?;
        values.resize(count, value);
        Ok(values)
    }

    pub(crate) fn reserve<T>(self, values: &mut Vec<T>, additional: usize, _role: &'static str, live_bytes: u128) -> Result<()> {
        self.storage().reserve(values, additional, live_bytes)
    }

    pub(crate) fn sliced<'b>(self, data: &'b DataFrame, start: usize) -> Frame<'b>
    where
        'a: 'b,
    {
        Frame {
            data,
            origin: self.origin + start,
            proof: self.proof,
            slots: self.slots,
            offset: self.offset + start,
            chain_stage: self.chain_stage,
            storage: self.storage,
            resident: self.resident,
            options: self.options,
        }
    }

    pub(crate) fn in_chain(mut self) -> Self {
        self.chain_stage = true;
        self
    }

    pub(crate) fn is_chain_stage(self) -> bool { self.chain_stage }

    pub(crate) fn slot(self, slot: usize) -> (&'a Column, usize) {
        (&self.slots[slot], self.offset)
    }

    pub(crate) fn try_slot(self, slot: usize) -> Option<(&'a Column, usize)> {
        Some((self.slots.get(slot)?, self.offset))
    }

    pub(crate) fn origin(self) -> usize { self.origin }

    pub(crate) fn with_origin(mut self, origin: usize) -> Self {
        self.origin = origin;
        self
    }

    pub(crate) fn data(self) -> &'a DataFrame { self.data }

    pub(crate) fn proof(self) -> Option<&'a LiveFrame> { self.proof }

    pub(crate) fn is_computed_at(self, pos: usize) -> bool {
        self.proof.is_some_and(|live| live.is_computed_at(pos))
    }

    pub(crate) fn check_computed_positions(self) -> Result<()> {
        self.proof.map_or(Ok(()), LiveFrame::check_computed_positions)
    }

    pub(crate) fn with_proof(mut self, proof: &'a LiveFrame) -> Self {
        self.proof = Some(proof);
        self
    }

    pub(crate) fn with_proof_opt(mut self, proof: Option<&'a LiveFrame>) -> Self {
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
    pub(crate) fn new(df: Frame<'a>, series: &'a [BoundNode]) -> Self {
        Self::rows(df, series, 0, df.height())
    }

    pub(crate) fn rows(df: Frame<'a>, series: &'a [BoundNode], start: usize, end: usize) -> Self {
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
        Ok(self.df.sliced(self.window.get().expect("operand range initialized"), self.start).inherit_storage(budgeted))
    }

    pub(crate) fn column(&self, slot: usize, default: &str) -> Result<Cow<'_, Column>> {
        self.column_in(slot, default, 0)
    }

    pub(crate) fn column_in(&self, slot: usize, default: &str, resident: u128) -> Result<Cow<'_, Column>> {
        let (input, start) = self.input_in(slot, default, resident)?;
        let end = start + self.len();
        if start == 0 && end == input.len() {
            return Ok(input);
        }
        let workspace = self.df.with_resident(resident).storage();
        workspace.check(self.len(), input.slice_bytes(start, end))?;
        input.slice(start, end).map(Cow::Owned)
    }

    /// Resolve a typed operand and the first row of its requested range.
    pub(crate) fn input_in(&self, slot: usize, default: &str, resident: u128) -> Result<(Cow<'_, Column>, usize)> {
        let (input, start) = match operand(self.series, slot) {
            Some(Node::Data(name)) => (input_column(&self.df, name)?, self.start),
            Some(Node::Name(name)) if self.df.has_column(name) => (input_column(&self.df, name)?, self.start),
            Some(Node::Command(cmd)) if let Some(slot) = cmd.args.slot => {
                let (column, offset) = self.df.slot(slot);
                (column, offset + self.start)
            }
            Some(node) => {
                let column = evaluate_node(self.operand_frame(self.df.with_resident(resident))?, node)?;
                require_numeric(&column)?;
                self.fit(slot, column.len(), self.len())?;
                return Ok((Cow::Owned(column), 0));
            }
            None if default.is_empty() => {
                return Err(VolasError::Directive(format!("series argument #{slot} is required")));
            }
            None => (input_column(&self.df, default)?, self.start),
        };
        require_numeric(input)?;
        if start.checked_add(self.len()).is_none_or(|end| end > input.len()) {
            return Err(VolasError::Shape(format!("series argument #{slot} does not cover the requested rows")));
        }
        Ok((Cow::Borrowed(input), start))
    }
}

#[cfg(test)]
mod tests {
    use volas_core::{Column, DataFrame, VolasError};

    use super::input_column;

    #[test]
    fn input_column_maps_missing_to_directive_error() {
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![1.0, 2.0])], None)
            .expect("frame");
        assert!(input_column(&df, "close").is_ok());
        let err = input_column(&df, "missing").unwrap_err();
        assert!(matches!(err, VolasError::Directive(ref msg) if msg.contains("missing")));
    }
}
