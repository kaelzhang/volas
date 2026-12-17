//! Admission for the Python objects in an encoded pickle, in addition to the
//! native buffers and continuation snapshot already charged by the caller.

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use volas_core::{Column, ColumnView, DataFrame, Index, IndexKind};

use super::{tz_state, VERSION};
use crate::pyheap::{self, Layout};

pub(super) struct PickleHeap {
    layout: Layout,
    array: u128,
}

impl PickleHeap {
    pub(super) fn new(py: Python<'_>) -> PyResult<Self> {
        let layout = pyheap::layout(py)?;
        let array = crate::numpy_array::pickle_array_metadata(py, &layout)?;
        Ok(Self { layout, array })
    }

    pub(super) fn layout(&self) -> &Layout { &self.layout }

    fn dict(&self, keys: &[&str]) -> u128 { self.layout.pickle_dict(keys) }
    fn list(&self, len: usize) -> u128 { self.layout.pickle_list(len) }
    fn tuple(&self, len: usize) -> u128 { self.layout.pickle_tuple(len) }
    fn text(&self, text: &str) -> u128 { self.layout.pickle_text(text) }
    fn int(&self, value: impl Into<i128>) -> u128 { self.layout.pickle_integer(value.into()) }
    fn count(&self, value: usize) -> u128 { self.int(value as i128) }
    fn name(&self, name: Option<&str>) -> u128 { name.map_or(0, |name| self.text(name)) }

    fn envelope(&self, kind: &str) -> u128 {
        self.text("volas") + self.int(VERSION) + self.text(kind) + self.tuple(1) + self.tuple(2)
    }

    fn column(&self, column: &Column) -> u128 {
        let payload = if matches!(column.view(), ColumnView::Str(..)) { 0 } else { self.array };
        self.tuple(3) + self.text(column.dtype().name()) + payload
            + if column.has_missing() { self.array } else { 0 }
    }

    fn index(&self, index: &Index) -> u128 {
        let bytes = match index.kind() {
            IndexKind::Range { start, len } => self.dict(&["kind", "name", "start", "len"])
                + self.text("range") + self.int(*start) + self.count(*len),
            IndexKind::IntRange(labels) => {
                let (start, step, len) = labels.parts();
                self.dict(&["kind", "name", "start", "step", "len"])
                    + self.text("integer_range") + self.int(start) + self.int(step) + self.count(len)
            }
            IndexKind::Int64(_) => self.dict(&["kind", "name", "labels"]) + self.text("int64") + self.array,
            IndexKind::Str(_) => self.dict(&["kind", "name", "labels"]) + self.text("str"),
            IndexKind::Datetime(_, tz) => self.dict(&["kind", "name", "labels", "tz"])
                + self.text("datetime") + self.array + self.name(tz_state(tz).as_deref()),
        };
        bytes + self.name(index.name())
    }

    fn tabular(&self, frame: &DataFrame) -> u128 {
        let columns = frame.columns().iter().map(|column| self.column(column)).sum::<u128>();
        self.index(frame.index()) + columns + self.list(frame.width())
    }

    pub(super) fn frame(&self, py: Python<'_>, frame: &DataFrame, record_len: usize) -> PyResult<u128> {
        let bytes_header = self.layout.pickle_typed_object(&py.get_type::<PyBytes>())?;
        Ok(self.envelope("DataFrame")
            + self.dict(&["format", "version", "type", "index", "columns", "continuation"])
            + self.tabular(frame)
            + frame.width() as u128 * (self.tuple(2) + crate::pyheap::POINTER)
            + bytes_header + crate::pyheap::native_buffer_bytes(record_len as u128 + 1))
    }

    pub(super) fn series(&self, series: &volas_core::Series) -> u128 {
        self.envelope("Series") + self.dict(&["format", "version", "type", "name", "column", "index"])
            + self.name(series.name()) + self.column(series.data()) + self.index(series.index())
    }

    pub(super) fn row(&self, frame: &DataFrame) -> u128 {
        self.envelope("Row") + self.dict(&["format", "version", "type", "names", "columns", "index"])
            + self.tabular(frame)
    }

    pub(super) fn timestamp(&self, ns: i64, tz: &volas_core::Tz) -> u128 {
        self.envelope("Timestamp") + self.dict(&["format", "version", "type", "ns", "tz"])
            + self.int(ns) + self.name(tz_state(tz).as_deref())
    }
}
