//! Resolve typed operand columns for a command over its input range.

use std::borrow::Cow;
use std::cell::OnceCell;

use volas_core::{Column, DataFrame, Result, VolasError};

use crate::exec::evaluate_node;
use crate::operands::{input_column, operand, require_numeric, Frame};
use crate::types::{BoundNode, Node};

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
            let (window, _) = self.df.slice_data_for_execution(
                self.start, self.end, &budgeted.storage(), 0,
            )?;
            let _ = self.window.set(window);
        }
        let window = self.window.get().expect("operand range initialized");
        Ok(self.df.sliced(window, self.start)
            .inherit_storage(budgeted)
            .with_resident(window.allocated_bytes()))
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
        let window_bytes = self.window.get().map_or(0, DataFrame::allocated_bytes);
        let workspace = self.df.with_resident(resident.saturating_add(window_bytes)).storage();
        crate::exec::slice_operand(&input, start, end, &workspace).map(Cow::Owned)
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
