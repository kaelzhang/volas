//! Resolve typed operand columns for the rows a command reads.

use volas_core::{Column, DataFrame, Result, VolasError};
use volas_compute::IndicatorOptions;

use crate::live::{LiveFrame, SourceView};
use crate::types::{BoundNode, Node, Number};

pub(crate) const SLOTS: usize = 8;

/// The `@` operand filling series slot `i`, if any: an absent slot or an empty name
/// leaves it to the command's default series.
pub(crate) fn operand(series: &[BoundNode], i: usize) -> Option<&BoundNode> {
    series
        .get(i)
        .filter(|n| !matches!(n, Node::Name(s) if s.is_empty()))
}

/// Validate the native numeric or Boolean dtype before handing a column to a kernel.
pub(crate) fn require_numeric(col: &Column) -> Result<()> {
    col.require_numeric().map_err(|_| VolasError::DType(format!(
            "directive operand must be a numeric column, got {}",
            col.dtype()
    )))
}

/// Error for a column a directive needs (explicit or default) that is absent from the frame.
pub(crate) fn missing_column(name: &str) -> VolasError {
    VolasError::ColumnNotFound(name.into())
}

/// Look up a physical input for a bound directive.
pub(crate) fn input_column<'a>(df: &'a DataFrame, name: &str) -> Result<&'a Column> {
    df.column(name)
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

/// A read-only frame view and the chain outputs available for the same rows. Slicing
/// the data keeps slot coordinates relative to the original output columns.
#[derive(Clone, Copy)]
pub(crate) struct Frame<'a> {
    data: &'a DataFrame,
    origin: usize,
    source: Option<SourceView<'a>>,
    slots: &'a [Column],
    offset: usize,
    retain_stage_inputs: bool,
    options: IndicatorOptions,
}

impl std::ops::Deref for Frame<'_> {
    type Target = DataFrame;

    fn deref(&self) -> &DataFrame {
        self.data
    }
}

impl<'a> Frame<'a> {
    pub(crate) fn new(data: &'a DataFrame) -> Self {
        Self::with_slots(data, &[])
    }

    pub(crate) fn live(live: &'a LiveFrame) -> Self {
        Self {
            data: live.frame(),
            origin: live.origin(),
            source: Some(live.source_view()),
            slots: &[],
            offset: 0,
            retain_stage_inputs: false,
            options: IndicatorOptions::default(),
        }
    }

    pub(crate) fn with_slots(data: &'a DataFrame, slots: &'a [Column]) -> Self {
        Self {
            data,
            origin: 0,
            source: None,
            slots,
            offset: 0,
            retain_stage_inputs: false,
            options: IndicatorOptions::default(),
        }
    }

    pub(crate) fn with_options(mut self, options: IndicatorOptions) -> Self {
        self.options = options;
        self
    }

    pub(crate) fn options(self) -> IndicatorOptions {
        self.options
    }

    pub(crate) fn sliced<'b>(self, data: &'b DataFrame, start: usize) -> Frame<'b>
    where
        'a: 'b,
    {
        Frame {
            data,
            origin: self.origin + start,
            source: self.source,
            slots: self.slots,
            offset: self.offset + start,
            retain_stage_inputs: self.retain_stage_inputs,
            options: self.options,
        }
    }

    /// Keep prices needed by a later selection when a stage's inputs can move out of reach.
    #[allow(dead_code)]
    pub(crate) fn with_retained_stage_inputs(mut self) -> Self {
        self.retain_stage_inputs = true;
        self
    }

    #[allow(dead_code)]
    pub(crate) fn retains_stage_inputs(self) -> bool { self.retain_stage_inputs }

    pub(crate) fn slot(self, slot: usize) -> (&'a Column, usize) {
        (&self.slots[slot], self.offset)
    }

    #[allow(dead_code)]
    pub(crate) fn try_slot(self, slot: usize) -> Option<(&'a Column, usize)> {
        Some((self.slots.get(slot)?, self.offset))
    }

    pub(crate) fn origin(self) -> usize { self.origin }

    pub(crate) fn with_origin(mut self, origin: usize) -> Self {
        self.origin = origin;
        self
    }

    pub(crate) fn data(self) -> &'a DataFrame { self.data }

    pub(crate) fn source(self) -> Option<SourceView<'a>> { self.source }

    pub(crate) fn is_computed_at(self, pos: usize) -> bool {
        self.source.is_some_and(|source| source.is_computed_at(pos))
    }

    pub(crate) fn check_computed_positions(self) -> Result<()> {
        self.source.map_or(Ok(()), SourceView::check_positions)
    }

    pub(crate) fn with_source(mut self, source: Option<SourceView<'a>>) -> Self {
        self.source = source;
        self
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
        assert!(matches!(err, VolasError::ColumnNotFound(ref column) if column == "missing"));
    }
}
