//! Resolve typed operand columns for the rows a command reads.

use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, ColumnView, DataFrame, MemoryBudget, Result, VolasError};
use volas_compute::IndicatorOptions;

use crate::live::LiveFrame;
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
    match col.view() {
        ColumnView::Str(..) | ColumnView::Datetime(..) => Err(VolasError::DType(format!(
            "directive operand must be a numeric column, got {}",
            col.dtype()
        ))),
        _ => Ok(()),
    }
}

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
    retain_stage_inputs: bool,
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
            retain_stage_inputs: false,
            storage,
            resident: 0,
            options: IndicatorOptions::default(),
        }
    }

    pub(crate) fn with_slots(data: &'a DataFrame, slots: &'a [Column], storage: &'a AdmittedWorkspace) -> Self {
        Self { data, origin: 0, proof: None, slots, offset: 0, retain_stage_inputs: false, storage, resident: 0, options: IndicatorOptions::default() }
    }

    pub(crate) fn with_storage<'b>(self, storage: &'b AdmittedWorkspace) -> Frame<'b>
    where 'a: 'b {
        Frame { data: self.data, origin: self.origin, proof: self.proof, slots: self.slots, offset: self.offset, retain_stage_inputs: self.retain_stage_inputs, storage, resident: 0, options: self.options }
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
            retain_stage_inputs: self.retain_stage_inputs,
            storage: self.storage,
            resident: self.resident,
            options: self.options,
        }
    }

    /// Keep prices needed by a later selection when a stage's inputs can move out of reach.
    pub(crate) fn with_retained_stage_inputs(mut self) -> Self {
        self.retain_stage_inputs = true;
        self
    }

    pub(crate) fn retains_stage_inputs(self) -> bool { self.retain_stage_inputs }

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
