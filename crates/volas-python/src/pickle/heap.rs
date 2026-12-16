//! Admission for the Python objects in an encoded pickle, in addition to the
//! native buffers and continuation snapshot already charged by the caller.

use pyo3::prelude::*;
use volas_compute::IndicatorOptions;
use volas_core::{Column, ColumnView, DataFrame, Index, IndexKind};
use volas_directive::live::{
    CheckpointBinding, LiveContinuation, SourceGeneration, WindowState,
};
use volas_time::{AggSpecSnapshot, FormingBarSnapshot};

use super::{error_state, tz_state, VERSION};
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

    fn named_columns(&self, columns: &[(String, Column)]) -> u128 {
        self.list(columns.len()) + columns.iter().map(|(name, column)| {
            self.tuple(2) + self.text(name) + self.column(column)
        }).sum::<u128>()
    }

    fn options(&self, options: IndicatorOptions) -> u128 {
        self.dict(&["nan_policy", "recursive_clock", "window_clock"])
            + self.text(options.nan_policy.as_str())
            + self.text(options.recursive_clock.state_name())
            + self.text(options.window_clock.state_name())
    }

    fn generation(&self, generation: SourceGeneration) -> u128 {
        self.tuple(3) + generation.words().into_iter().map(|word| self.int(word)).sum::<u128>()
    }

    fn binding(&self, binding: &CheckpointBinding) -> u128 {
        use volas_directive::live::CheckpointPhase;
        let phase = match binding.phase {
            CheckpointPhase::Closed => "closed",
            CheckpointPhase::Forming => "forming",
        };
        self.dict(&["key", "options", "source", "history_start", "covered", "phase"])
            + self.text(&binding.key) + self.options(binding.options) + self.generation(binding.source)
            + self.count(binding.history_start) + self.tuple(2)
            + self.count(binding.covered.start) + self.count(binding.covered.end) + self.text(phase)
    }

    fn coordinates(&self, rows: &[usize]) -> u128 {
        self.list(rows.len()) + rows.iter().map(|&row| self.count(row)).sum::<u128>()
    }

    fn continuation(&self, continuation: &LiveContinuation) -> PyResult<u128> {
        let spans = &continuation.source_history.spans;
        let history = self.list(spans.len()) + spans.iter().map(|span| {
            self.tuple(3) + self.count(span.rows.start) + self.count(span.rows.end)
                + self.generation(span.generation)
        }).sum::<u128>();
        let mut bytes = history + self.named_columns(&continuation.lead)
            + self.count(continuation.origin) + self.count(continuation.lead_rows)
            + self.list(continuation.computed.len());
        for column in &continuation.computed {
            bytes += self.dict(&[
                "name", "binding_key", "options", "valid_rows", "since", "first_present",
                "state", "state_before_last", "checkpoint", "lost",
            ]) + self.text(&column.name) + self.text(&column.binding_key)
                + self.options(column.options) + self.count(column.valid_rows)
                + self.count(column.since) + column.first_present.map_or(0, |row| self.count(row));
            for endpoint in [&column.state, &column.state_before_last].into_iter().flatten() {
                bytes += self.dict(&["binding", "words"]) + self.binding(&endpoint.binding) + self.array;
            }
            if let Some(point) = &column.checkpoint {
                bytes += self.binding(point.binding());
                if point.state.is_some() {
                    bytes += self.dict(&["binding", "kind", "state"]) + self.text("state") + self.array;
                } else {
                    let keys = ["binding", "kind", "columns", "positions", "generations", "stages"];
                    let mut count = 3;
                    bytes += self.text("raw") + self.named_columns(&point.raw);
                    if let Some(rows) = point.observation_positions() {
                        count += 2;
                        let generations = point.observation_generations();
                        bytes += self.coordinates(rows) + self.list(generations.len())
                            + generations.iter().map(|run| {
                                self.tuple(2) + self.count(run.end) + self.generation(run.token)
                            }).sum::<u128>();
                    }
                    let stages = point.stage_history();
                    if !stages.is_empty() {
                        count += 1;
                        bytes += self.list(stages.len()) + stages.iter().map(|stage| {
                            self.tuple(2) + self.coordinates(stage.positions()) + self.column(stage.input())
                        }).sum::<u128>();
                    }
                    bytes += self.dict(&keys[..count]);
                }
            }
            if let Some(error) = &column.lost {
                let (kind, message) = error_state(error)?;
                bytes += self.tuple(2) + self.text(kind) + self.text(&message);
            }
        }
        Ok(bytes)
    }

    fn time_frame(&self, tf: &FormingBarSnapshot<'_>, spec: &AggSpecSnapshot<&str>, empty: bool) -> u128 {
        let keys = ["label", "default", "ohlcv_defaults", "by_name", "skipna", "min_count",
            "nan_policy", "open", "raw_schema"];
        let mut bytes = self.dict(&keys[..8 + usize::from(empty)])
            + self.text(tf.time_frame.label()) + self.text(spec.default.name())
            + self.count(spec.options.min_count) + self.text(spec.options.nan_policy.as_str())
            + self.list(spec.by_name.len());
        for (name, agg) in &spec.by_name {
            bytes += self.tuple(2) + self.text(name) + self.text(agg.name());
        }
        if let Some(open) = tf.open_bars {
            bytes += self.dict(&["names", "columns", "index"]) + self.tabular(open);
        }
        if empty {
            if let Some(seed) = tf.empty_raw_seed {
                bytes += self.list(seed.width());
                for (name, column) in seed.names().iter().zip(seed.columns()) {
                    bytes += self.tuple(2) + self.text(name) + self.text(column.dtype().name());
                }
            }
        }
        bytes
    }

    pub(super) fn frame(
        &self,
        frame: &DataFrame,
        continuation: &LiveContinuation,
        tf: Option<(&FormingBarSnapshot<'_>, &AggSpecSnapshot<&str>)>,
        window: Option<&WindowState>,
    ) -> PyResult<u128> {
        let mut bytes = self.envelope("DataFrame") + self.dict(&[
            "format", "version", "type", "names", "columns", "index", "origin", "stale_by_write",
            "lead_rows", "lead", "source_history", "computed", "time_frame", "window",
        ]) + self.tabular(frame) + self.continuation(continuation)?;
        if let Some((tf, spec)) = tf {
            bytes += self.time_frame(tf, spec, frame.height() == 0);
        }
        if let Some(window) = window {
            bytes += self.dict(&["window", "max_lookback", "declared"])
                + self.count(window.window()) + self.count(window.lookback())
                + self.layout.text_list_bytes(window.declared().len(), window.declared().iter().map(String::as_str));
        }
        Ok(bytes)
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

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::{PyList, PyTuple};
    use volas_directive::live::{GenerationSpan, SourceHistory};

    #[test]
    fn source_history_quotes_nested_generation_tuples_and_their_integers() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let heap = PickleHeap::new(py).unwrap();
            let mut continuation = LiveContinuation {
                origin: 0,
                stale_by_write: false,
                lead_rows: 0,
                lead: Vec::new(),
                computed: Vec::new(),
                source_history: SourceHistory { spans: Vec::new() },
            };
            let empty_quote = heap.continuation(&continuation).unwrap();
            continuation.source_history.spans.extend((0..512).map(|row| GenerationSpan {
                rows: row..row + 1,
                generation: SourceGeneration::from_words([u64::MAX - 1, u64::MAX - 2, 1_000 + row as u64]).unwrap(),
            }));
            let state = crate::pickle_continuation::write_source_history(py, &continuation.source_history).unwrap();
            let sizeof = py.import("sys").unwrap().getattr("getsizeof").unwrap();
            let size = |item: &Bound<'_, PyAny>| -> u128 {
                sizeof.call1((item,)).unwrap().extract().unwrap()
            };
            let mut minimum = size(state.as_any()) - size(PyList::empty(py).as_any());
            for row in state.iter() {
                let row = row.cast_exact::<PyTuple>().unwrap();
                minimum += size(row.as_any());
                let generation = row.get_item(2).unwrap();
                minimum += size(&generation);
                let generation = generation.cast_exact::<PyTuple>().unwrap();
                minimum += generation.iter().map(|word| size(&word)).sum::<u128>();
            }
            assert!(heap.continuation(&continuation).unwrap() - empty_quote >= minimum);
        });
    }
}

#[cfg(test)]
mod aggregation_encoding {
    use super::*;
    use pyo3::types::{PyDict, PyString};
    use volas_core::{MemoryBudget, Validity};
    use volas_time::Agg;

    #[test]
    fn pickle_encoding_refunds_a_refused_override_directory_and_preserves_sorted_fields() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let labels = Column::datetime_with(vec![0, 1], Validity::dense()).unwrap();
            let index = Index::from_column(&labels).unwrap();
            let frame = DataFrame::new(
                vec!["close".into(), "volume".into()],
                vec![Column::f64(vec![1., 2.]), Column::f64(vec![3., 4.])],
                Some(index),
            ).unwrap();
            let source = crate::frame::PyDataFrame::plain(frame).unwrap();
            let overrides = PyDict::new(py);
            overrides.set_item("volume", "sum").unwrap();
            overrides.set_item("close", "last").unwrap();
            let source = source.cumulate(
                py, PyString::new(py, "5m").as_any(), Some(&overrides), true,
                crate::convert::PyCount::Valid(1), "propagate",
            ).unwrap();

            let mut budget = MemoryBudget::host_default();
            let initial = budget.committed();
            let (result, fired) = crate::entry_budget::refuse_next_layout(
                2 * size_of::<(&str, Agg)>(), align_of::<(&str, Agg)>(),
                || source.pickle_state_in(py, &mut budget),
            );
            assert!(fired, "the admitted override directory must reach the allocator");
            let error = result.unwrap_err();
            assert!(error.is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
            assert!(error.to_string().contains("aggregation override references"));
            assert_eq!(budget.committed(), initial);
            let state = source.pickle_state_in(py, &mut budget).unwrap();
            let held = state.get_item("time_frame").unwrap().unwrap().cast_into::<PyDict>().unwrap();
            let by_name: Vec<(String, String)> = held.get_item("by_name").unwrap().unwrap().extract().unwrap();
            let expected = [("close".to_owned(), "last".to_owned()), ("volume".to_owned(), "sum".to_owned())];
            assert_eq!(by_name, expected);
            assert_eq!(budget.committed(), initial);
        });
    }
}
