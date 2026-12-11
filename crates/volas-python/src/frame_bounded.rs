//! Python boundary for bounded rolling-window frames (`window=` / `max_lookback=`).
//! Retention state (`WindowState`), compaction, warm-up observation, and checkpoint
//! carryover all live in `volas_directive::live::{LiveFrame, WindowState}`.

use pyo3::prelude::*;
use volas_core::{IndicatorOptions, MemoryBudget};
use volas_directive::live::{BoundRejection, WindowState};
use volas_directive::types::Ast;
use volas_directive::{parse, stringify};

use crate::errors::pyerr;
use crate::frame::PyDataFrame;

/// The windowed-frame lookback bound — how `max_lookback=` is supplied: either an
/// explicit row count, or a list of directives whose warm-up and resume reach
/// determine it.
pub(crate) enum LookbackBound {
    Count(crate::convert::PyCount),
    Directives(Vec<String>),
}

impl<'py> FromPyObject<'_, 'py> for LookbackBound {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        match crate::convert::index_integer(&ob)? {
            Some(integer) => Ok(Self::Count(crate::convert::PyCount::from_py_int(&integer)?)),
            None => Ok(Self::Directives(crate::sequence::string_items(
                &ob,
                "lookback directives",
            )?)),
        }
    }
}

/// A windowed frame's construction arguments, validated: its retention and the declared
/// directives (`max_lookback=[...]`), parsed.
pub(crate) struct Bounds {
    state: WindowState,
    declared: Vec<String>,
    options: IndicatorOptions,
    require_directive: bool,
}

fn missing_directive_declaration() -> PyErr {
    crate::errors::val_err(
        "non-default indicator options require a directive in columns or max_lookback",
    )
}

fn format_bound_rejection(rejection: BoundRejection, text: &str) -> PyErr {
    if rejection.is_declared {
        return crate::errors::val_err(format!(
            "cannot compute '{text}' from this windowed frame's rows: {}. It is declared — \
             read its column df['{}'].",
            rejection.reason, rejection.canonical
        ));
    }
    crate::errors::val_err(format!(
        "cannot compute '{text}' on this windowed frame: {}. Declare it when constructing \
         the frame — DataFrame(data, window={}, max_lookback=[..., '{text}']) — and read its \
         column df['{text}'], or compute it on an unbounded frame.",
        rejection.reason, rejection.window
    ))
}

pub(crate) fn require_directive_declaration(bounds: &mut Option<Bounds>) -> PyResult<()> {
    let bounds = bounds
        .as_mut()
        .filter(|bounds| !bounds.declared.is_empty())
        .ok_or_else(missing_directive_declaration)?;
    bounds.require_directive = true;
    Ok(())
}

/// Validate the windowing arguments — before any data is touched. `max_lookback` only
/// applies with `window`; with `window` it is required, an int or a non-empty list of
/// directives (whose largest lookback or resume reach is the margin).
pub(crate) fn bounds(
    window: Option<crate::convert::PyCount>,
    max_lookback: Option<LookbackBound>,
    options: IndicatorOptions,
) -> PyResult<Option<Bounds>> {
    let Some(w) = window else {
        if max_lookback.is_some() {
            return Err(crate::errors::val_err(
                "max_lookback only applies to a windowed frame — pass window=",
            ));
        }
        return Ok(None);
    };
    let w = w.into_positive("window")?;
    let (state, declared) = match max_lookback {
        None => {
            return Err(crate::errors::val_err(
                "a windowed frame needs its lookback bound — pass max_lookback= \
                 (an int, or a list of directives to derive it from)",
            ))
        }
        Some(LookbackBound::Count(l)) => (
            WindowState::new(w, l.into_non_negative("max_lookback")?).map_err(pyerr)?,
            Vec::new(),
        ),
        Some(LookbackBound::Directives(inds)) => {
            if inds.is_empty() {
                return Err(crate::errors::val_err(
                    "max_lookback=[] declares no directive — pass the directives the frame \
                     computes, or an int (max_lookback=0 for none)",
                ));
            }
            let state = WindowState::from_directives(w, inds.iter().map(String::as_str))
                .map_err(pyerr)?;
            (state, inds)
        }
    };
    Ok(Some(Bounds {
        state,
        declared,
        options,
        require_directive: false,
    }))
}

impl PyDataFrame {
    /// This freshly built frame, bounded by `bounds` when given.
    pub(crate) fn bounded(mut self, bounds: Option<Bounds>) -> PyResult<Self> {
        volas_directive::live::namespace::validate_schema(&self.inner).map_err(pyerr)?;
        if let Some(b) = bounds {
            self.bound(b)?;
        }
        Ok(self)
    }

    fn bound(
        &mut self,
        Bounds {
            state,
            declared,
            options,
            require_directive,
        }: Bounds,
    ) -> PyResult<()> {
        self.inner.install_window(state).map_err(pyerr)?;
        let mut nodes = Vec::with_capacity(declared.len());
        for text in &declared {
            let parsed = parse(text).map_err(pyerr)?;
            let node = Self::bind(&self.inner, &parsed)?;
            if matches!(node.node(), volas_directive::types::Node::Data(_)) {
                continue;
            }
            self.inner.check_kept(&node, text).map_err(pyerr)?;
            let storage = stringify(&node);
            self.check_declarable(&storage, text)?;
            nodes.push((storage, std::sync::Arc::new(node)));
        }
        if require_directive && nodes.is_empty() {
            return Err(missing_directive_declaration());
        }
        for (canonical, node) in &nodes {
            if self.inner.is_computed(canonical) {
                self.require_cached_options(canonical, options)?;
            } else {
                self.cache_new(canonical, node, options)?;
            }
            self.inner.declare_window_column(canonical.clone());
        }
        self.maybe_compact()?;
        Ok(())
    }

    fn check_declarable(&self, canonical: &str, text: &str) -> PyResult<()> {
        let Some(actual) = volas_directive::live::namespace::data_column_name(&self.inner, canonical, true) else {
            return Ok(());
        };
        if actual == canonical {
            return Err(crate::errors::val_err(format!(
                "cannot declare '{text}': its column name '{canonical}' is a data column of this \
                 DataFrame. Rename the data column — df.rename(columns={{'{canonical}': \
                 '{canonical}_data'}}) — or declare another directive."
            )));
        }
        Err(crate::errors::val_err(format!(
            "cannot declare '{text}': its column name '{canonical}' shares directive identity \
             with data column '{actual}' of this DataFrame. Rename the data column — \
             df.rename(columns={{'{actual}': '{actual}_data'}}) — or declare another directive."
        )))
    }

    /// Whether a directive requested after construction can be computed exactly on this frame.
    pub(crate) fn admit_bound(&self, bound: &Ast, text: &str) -> PyResult<()> {
        self.inner
            .check_bound_admission(bound)
            .map_err(|rejection| format_bound_rejection(rejection, text))
    }

    /// Keep only declarations whose cached column survived a successful data write.
    pub(crate) fn prune_window_declarations(&mut self) {
        self.inner.prune_window_declarations();
    }

    /// The physical start of the currently retained window and margin.
    pub(crate) fn retained_start(&self) -> usize {
        self.inner.retained_start()
    }

    /// After a data change of a bounded frame: refresh cold cached columns so their
    /// warm-up positions are recorded before compaction drops prior rows.
    pub(crate) fn observe_warmup(&mut self) {
        if self.inner.observe_warmup() {
            self.record_write();
        }
    }

    /// After rows were added: compact the head once physical rows reach the drop bound.
    pub(crate) fn maybe_compact(&mut self) -> PyResult<()> {
        let Some(w) = self.inner.window() else {
            return Ok(());
        };
        if self.inner.frame().height() >= w.drop_bound() {
            let keep = w.capacity();
            self.compact(keep)?;
        }
        Ok(())
    }

    fn compact(&mut self, keep: usize) -> PyResult<()> {
        self.inner
            .compact_to(keep, &mut MemoryBudget::host_default())
            .map_err(pyerr)?;
        self.record_write();
        Ok(())
    }
}

#[cfg(test)]
mod compact_atomicity_tests {
    use pyo3::exceptions::PyMemoryError;
    use pyo3::prelude::*;
    use volas_core::{host_memory, Column, DataFrame};

    use super::*;

    #[test]
    fn compact_failure_leaves_checkpoints_and_pending_unchanged() {
        crate::entry_budget::initialize();
        Python::attach(|py| {
            let cell_len = 16_000_000usize;
            let ncols = (host_memory() / (cell_len as u64 * 4) + 2) as usize;
            let big = "a".repeat(cell_len);
            let shared = Column::str(vec![
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                big.clone(),
                big.clone(),
                big.clone(),
                big,
            ]);
            let mut names = Vec::with_capacity(ncols + 1);
            let mut cols = Vec::with_capacity(ncols + 1);
            names.push("close".to_string());
            cols.push(Column::f64((1..=8).map(|i| i as f64).collect()));
            for i in 0..ncols {
                names.push(format!("s{i}"));
                cols.push(shared.clone());
            }
            let inner = DataFrame::new(names, cols, None).unwrap();
            let mut pf = PyDataFrame::plain(inner).unwrap();
            pf.inner.set_window(WindowState::new(2, 2).unwrap());

            for text in ["ema:3", "ema:4"] {
                let parsed = parse(text).unwrap();
                let bound = PyDataFrame::bind(&pf.inner, &parsed).unwrap();
                let canonical = stringify(&bound);
                assert_eq!(canonical, text);
                let node = std::sync::Arc::new(bound);
                pf.cache_new(&canonical, &node, IndicatorOptions::default())
                    .unwrap();
                pf.inner.declare_window_column(canonical);
            }

            let old_ema3 = volas_directive::checkpoint_at(&pf.inner, "ema:3", 1)
                .unwrap()
                .unwrap();
            let pending_ema3 = volas_directive::checkpoint_at(&pf.inner, "ema:3", 3)
                .unwrap()
                .unwrap();
            let old_ema4 = volas_directive::checkpoint_at(&pf.inner, "ema:4", 1)
                .unwrap()
                .unwrap();
            pf.inner
                .set_computed_checkpoint("ema:3", Ok(old_ema3.clone()))
                .unwrap();
            pf.inner
                .set_computed_pending("ema:3", Some(pending_ema3))
                .unwrap();
            pf.inner
                .set_computed_checkpoint("ema:4", Ok(old_ema4.clone()))
                .unwrap();
            assert!(pf.inner.has_computed_pending("ema:3", 3));
            assert_eq!(pf.inner.computed_checkpoint("ema:3"), Some(&old_ema3));
            assert_eq!(pf.inner.computed_checkpoint("ema:4"), Some(&old_ema4));

            let err = pf.compact(4).unwrap_err();
            assert!(
                err.is_instance_of::<PyMemoryError>(py),
                "expected MemoryError, got {err}"
            );
            assert_eq!(pf.inner.frame().height(), 8);
            assert_eq!(pf.inner.origin(), 0);
            assert!(
                pf.inner.has_computed_pending("ema:3", 3),
                "pending checkpoint was consumed before compact_tail succeeded"
            );
            assert_eq!(
                pf.inner.computed_checkpoint("ema:3"),
                Some(&old_ema3),
                "ema:3 checkpoint was overwritten before compact_tail succeeded"
            );
            assert_eq!(
                pf.inner.computed_checkpoint("ema:4"),
                Some(&old_ema4),
                "ema:4 checkpoint was overwritten before compact_tail succeeded"
            );

            let lead_ncols = (host_memory() / cell_len as u64 + 2) as usize;
            let lead_big = "b".repeat(cell_len);
            let mut lead_cells = vec![String::new(); 16];
            lead_cells[9] = lead_big;
            let lead_shared = Column::str(lead_cells);
            let mut lnames = Vec::with_capacity(lead_ncols + 1);
            let mut lcols = Vec::with_capacity(lead_ncols + 1);
            lnames.push("close".to_string());
            lcols.push(Column::f64((1..=16).map(|i| i as f64).collect()));
            for i in 0..lead_ncols {
                lnames.push(format!("s{i}"));
                lcols.push(lead_shared.clone());
            }
            let mut lpf =
                PyDataFrame::plain(DataFrame::new(lnames, lcols, None).unwrap()).unwrap();
            lpf.inner.set_window(WindowState::new(2, 4).unwrap());
            for text in ["ma:5", "ema:3", "ema:4"] {
                let parsed = parse(text).unwrap();
                let bound = PyDataFrame::bind(&lpf.inner, &parsed).unwrap();
                let canonical = stringify(&bound);
                assert_eq!(canonical, text);
                let node = std::sync::Arc::new(bound);
                lpf.cache_new(&canonical, &node, IndicatorOptions::default())
                    .unwrap();
                lpf.inner.declare_window_column(canonical);
            }
            let old_l3 = volas_directive::checkpoint_at(&lpf.inner, "ema:3", 4)
                .unwrap()
                .unwrap();
            let pending_l3 = volas_directive::checkpoint_at(&lpf.inner, "ema:3", 9)
                .unwrap()
                .unwrap();
            let old_l4 = volas_directive::checkpoint_at(&lpf.inner, "ema:4", 4)
                .unwrap()
                .unwrap();
            lpf.inner
                .set_computed_checkpoint("ema:3", Ok(old_l3.clone()))
                .unwrap();
            lpf.inner
                .set_computed_pending("ema:3", Some(pending_l3))
                .unwrap();
            lpf.inner
                .set_computed_checkpoint("ema:4", Ok(old_l4.clone()))
                .unwrap();
            assert!(lpf.inner.has_computed_pending("ema:3", 9));
            assert_eq!(lpf.inner.computed_checkpoint("ema:3"), Some(&old_l3));
            assert_eq!(lpf.inner.computed_checkpoint("ema:4"), Some(&old_l4));

            let err = lpf.compact(6).unwrap_err();
            assert!(
                err.is_instance_of::<PyMemoryError>(py),
                "expected MemoryError, got {err}"
            );
            assert_eq!(lpf.inner.frame().height(), 16);
            assert_eq!(lpf.inner.origin(), 0);
            assert!(
                lpf.inner.has_computed_pending("ema:3", 9),
                "pending checkpoint was consumed before compact_tail succeeded"
            );
            assert_eq!(
                lpf.inner.computed_checkpoint("ema:3"),
                Some(&old_l3),
                "ema:3 checkpoint was overwritten before compact_tail succeeded"
            );
            assert_eq!(
                lpf.inner.computed_checkpoint("ema:4"),
                Some(&old_l4),
                "ema:4 checkpoint was overwritten before compact_tail succeeded"
            );
        });
    }
}
