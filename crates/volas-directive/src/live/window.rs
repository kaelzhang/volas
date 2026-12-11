//! Bounded rolling-window retention (`WindowState`), lookback declarations,
//! bounded-window directive admission, hidden-margin column preparation, and
//! absolute-origin admission.

use volas_core::{Column, DType, Result, VolasError};

use super::history::History;
use super::LiveFrame;
use crate::types::Ast;

/// A bounded frame's retention configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowState {
    /// The output window M — the logical row count once warmed.
    window: usize,
    /// The hidden margin (`max_lookback`), shared by evaluation and continuation.
    lookback: usize,
    /// The rows retained after a drop: `window.max(2) + lookback`.
    capacity: usize,
    /// The physical row count that triggers a drop: twice the capacity.
    bound: usize,
    /// The columns the frame keeps by declaration (canonical names).
    declared: Vec<String>,
}

impl WindowState {
    /// Construct the retention of a `window`-row frame with a `lookback`-row margin.
    pub fn new(window: usize, lookback: usize) -> Result<Self> {
        if window == 0 {
            return Err(VolasError::Value("window must be a positive integer".into()));
        }
        let too_large = || {
            VolasError::Value(format!(
                "window={window} with max_lookback={lookback} is too large: the frame could not \
                 count the rows it retains"
            ))
        };
        let capacity = window.max(2).checked_add(lookback).ok_or_else(too_large)?;
        let bound = capacity.checked_mul(2).ok_or_else(too_large)?;
        Ok(Self {
            window,
            lookback,
            capacity,
            bound,
            declared: Vec::new(),
        })
    }

    /// Construct a restored retention with its `declared` columns.
    pub fn restored(window: usize, lookback: usize, declared: Vec<String>) -> Result<Self> {
        let mut state = Self::new(window, lookback)?;
        state.declared = declared;
        Ok(state)
    }

    /// Construct a bounded window whose margin is the largest lookback or resume reach
    /// across a non-empty list of directive strings.
    pub fn from_directives<'a>(
        window: usize,
        directives: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self> {
        if window == 0 {
            return Err(VolasError::Value("window must be a positive integer".into()));
        }
        let mut max = 0usize;
        let mut any = false;
        for d in directives {
            any = true;
            let node = crate::parse(d)?;
            let reach = crate::lookback::reach(&node);
            max = max.max(reach.lookback).max(reach.resume);
        }
        if !any {
            return Err(VolasError::Value(
                "window lookback directives must not be empty".into(),
            ));
        }
        Self::new(window, max)
    }

    /// Lookback margin required to keep `node` on a bounded frame.
    pub fn kept_margin(node: &Ast) -> usize {
        let reach = crate::lookback::reach(node);
        if reach.history.recursive() {
            reach.lookback.max(reach.resume)
        } else {
            reach.lookback
        }
    }

    /// Verify that `node` fits within this window's lookback margin.
    pub fn check_kept(&self, node: &Ast, text: &str) -> Result<()> {
        let lookback = Self::kept_margin(node);
        if lookback > self.lookback {
            return Err(VolasError::Value(format!(
                "cannot keep '{text}' on a windowed frame with max_lookback={}: it reads {lookback} \
                 rows before each row. Declare it in max_lookback, or drop the column first.",
                self.lookback
            )));
        }
        Ok(())
    }

    /// The columns the frame keeps by declaration (canonical names).
    pub fn declared(&self) -> &[String] {
        &self.declared
    }

    /// Mutable access to declared columns during construction.
    pub(crate) fn set_declared(&mut self, declared: Vec<String>) {
        self.declared = declared;
    }

    /// Record a canonical column name in the window's declared list if absent.
    pub(crate) fn add_declared(&mut self, name: String) {
        if !self.declared.contains(&name) {
            self.declared.push(name);
        }
    }

    /// Retain only declared columns that satisfy `keep`.
    pub(crate) fn retain_declared(&mut self, mut keep: impl FnMut(&str) -> bool) {
        self.declared.retain(|name| keep(name.as_str()));
    }

    /// The output window M — the logical row count once warmed.
    #[inline]
    pub fn window(&self) -> usize {
        self.window
    }

    /// The hidden margin (`max_lookback`), shared by evaluation and continuation.
    #[inline]
    pub fn lookback(&self) -> usize {
        self.lookback
    }

    /// The rows retained after a drop: `window.max(2) + lookback`.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The physical row count that triggers head compaction.
    #[inline]
    pub fn drop_bound(&self) -> usize {
        self.bound
    }

    /// The window and its margin, `window + lookback` rows.
    #[inline]
    pub fn window_and_margin(&self) -> usize {
        self.window + self.lookback
    }

    /// Visible `(start, len)` within a physical frame of `height` rows.
    #[inline]
    pub fn logical_range(&self, height: usize) -> (usize, usize) {
        let len = height.min(self.window);
        (height - len, len)
    }

    /// The exclusive end must fit in a row number and, for carried state, a float64 word.
    #[inline]
    pub fn admit_origin(origin: usize, height: usize, carried: bool) -> Result<usize> {
        let end = origin.checked_add(height).ok_or_else(|| origin_overflow(origin, height))?;
        if end as u64 > volas_core::numeric::F64_EXACT_INT && carried {
            return Err(carried_origin_overflow(origin, height));
        }
        Ok(end)
    }

    /// Validate a restored window state against the frame's height and cached columns.
    pub fn admit_restored<'a>(
        &self,
        height: usize,
        cached: impl IntoIterator<Item = (&'a str, &'a Ast)>,
        is_computed: impl Fn(&str) -> bool,
    ) -> Result<()> {
        let refuse = |why: String| VolasError::Value(format!("the window state is not the frame's own: {why}"));
        for (name, node) in cached {
            let lookback = Self::kept_margin(node);
            if lookback > self.lookback {
                return Err(refuse(format!(
                    "it keeps {} rows before each row (max_lookback), and the cached column '{name}' reads {lookback}",
                    self.lookback
                )));
            }
        }
        let mut seen = volas_core::SeededHashSet::default();
        for name in &self.declared {
            if !is_computed(name) {
                return Err(refuse(format!("it declares '{name}', which is no cached column")));
            }
            if !seen.insert(name.as_str()) {
                return Err(refuse(format!("it declares '{name}' twice")));
            }
        }
        if height >= self.bound {
            return Err(refuse(format!("it holds {height} rows, at or past its drop bound of {}", self.bound)));
        }
        Ok(())
    }
}

#[cold]
#[inline(never)]
fn origin_overflow(origin: usize, height: usize) -> VolasError {
    VolasError::Overflow(format!("{height} rows at position {origin} exceed the absolute row limit"))
}

#[cold]
#[inline(never)]
fn carried_origin_overflow(origin: usize, height: usize) -> VolasError {
    VolasError::Overflow(format!("{height} rows at position {origin} exceed the float64-exact absolute row limit (2^53)"))
}

/// Structured reason why a directive cannot be computed on-demand on a bounded [`LiveFrame`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundRejection {
    /// Language-neutral explanation of why the directive exceeds the bounded frame's policy.
    pub reason: String,
    /// Canonical directive spelling.
    pub canonical: String,
    /// Whether the directive is already materialized as a computed column on the frame.
    pub is_declared: bool,
    /// The frame's logical output window length.
    pub window: usize,
}

impl BoundRejection {
    /// Language-neutral [`VolasError`] describing the rejection.
    pub fn into_error(self, text: &str) -> VolasError {
        if self.is_declared {
            VolasError::Value(format!(
                "cannot compute '{text}' from this windowed frame's rows: {}. It is declared — \
                 read its column '{}'.",
                self.reason, self.canonical
            ))
        } else {
            VolasError::Value(format!(
                "cannot compute '{text}' on this windowed frame: {}. Declare it when constructing \
                 the frame, or compute it on an unbounded frame.",
                self.reason
            ))
        }
    }
}

impl LiveFrame {
    /// Install a bounded [`WindowState`], verify every already-cached computed column fits
    /// within its lookback margin, and seed checkpoints for carried states.
    pub fn install_window(&mut self, state: WindowState) -> Result<()> {
        for name in self.frame.names() {
            if let Some(directive) = self.computed_directive(name) {
                state.check_kept(directive, name)?;
            }
        }
        let staged = self.stage_carried_checkpoints()?;
        self.set_window(state);
        self.commit_carried_checkpoints(staged);
        Ok(())
    }

    /// Verify that `node` fits within this frame's bounded lookback margin (no-op when unbounded).
    pub fn check_kept(&self, node: &Ast, text: &str) -> Result<()> {
        match self.window.as_ref() {
            Some(w) => w.check_kept(node, text),
            None => Ok(()),
        }
    }

    /// Check whether a directive requested after construction can be computed on-demand
    /// on this frame, returning a structured [`BoundRejection`] if refused.
    pub fn check_bound_admission(&self, bound: &Ast) -> std::result::Result<(), BoundRejection> {
        let Some(w) = self.window.as_ref() else {
            return Ok(());
        };
        let reach = crate::lookback::reach(bound);
        let reason = match reach.history {
            History::Window if reach.lookback <= w.lookback() => return Ok(()),
            History::Window => format!(
                "it reads {} rows before each row, more than the {} it keeps (max_lookback)",
                reach.lookback,
                w.lookback()
            ),
            History::Accumulating => {
                "it carries a running accumulator (a class-2 directive)".to_string()
            }
            History::Counted => "it counts a run of rows (a class-3 directive)".to_string(),
            History::Recursive => format!(
                "each of its values depends on every row before it, and the frame keeps only its \
                 last {} rows",
                w.capacity()
            ),
        };
        let canonical = crate::stringify(bound);
        let is_declared = self.is_computed(&canonical);
        Err(BoundRejection {
            reason,
            canonical,
            is_declared,
            window: w.window(),
        })
    }

    /// Validate whether a directive requested after construction can be computed on-demand
    /// on this frame, returning a language-neutral [`VolasError`] on refusal.
    pub fn admit_bound(&self, bound: &Ast, text: &str) -> Result<()> {
        self.check_bound_admission(bound)
            .map_err(|rejection| rejection.into_error(text))
    }

    /// Prepare a whole-column assignment over visible rows, returning the physical column
    /// and the number of leading hidden-margin rows whose raw history is preserved.
    ///
    /// An unbounded frame stores `values` as they are. A windowed frame writes its visible
    /// rows only: its hidden margin keeps the history it holds — an existing column's own
    /// values converted losslessly into `values.dtype()` (including exact `f64 -> f32`
    /// narrowing) — or, for a new column, missing values.
    pub fn prepare_whole_column(&self, name: &str, values: Column) -> Result<(Column, usize)> {
        let (start, rows) = self.logical_range();
        if start == 0 {
            if (self.frame.width() > 0 || self.frame.height() > 0) && values.len() != rows {
                return Err(VolasError::Shape(format!(
                    "column {name:?} has length {} but frame height is {rows}",
                    values.len()
                )));
            }
            return Ok((values, 0));
        }
        if values.len() != rows {
            return Err(VolasError::Value(format!(
                "length of values ({}) does not match the window length ({rows})",
                values.len()
            )));
        }
        let dtype = values.dtype();
        let hidden_msg = || {
            format!(
                "cannot assign {dtype} values to column '{name}' of a windowed frame: its \
                 hidden rows (the max_lookback margin) hold values {dtype} cannot hold exactly"
            )
        };
        let (mut col, protected_rows) = match self.frame.column(name) {
            Ok(old) => {
                let hidden = old.slice(0, start)?;
                let kept = hidden
                    .convert_lossless(dtype, &mut volas_core::MemoryBudget::host_default())
                    .map_err(|e| e.with_message(hidden_msg()))?;
                let narrows_float = old.dtype() == DType::F64 && dtype == DType::F32;
                if narrows_float
                    && (0..start).any(|row| {
                        if !hidden.is_valid(row) {
                            return false;
                        }
                        let was = hidden.get_f64(row);
                        let now = kept.get_f64(row);
                        was.to_bits() != now.to_bits() && !(was.is_nan() && now.is_nan())
                    })
                {
                    return Err(VolasError::PrecisionLoss(hidden_msg()));
                }
                let preserves_raw = !self.is_computed(name)
                    && (narrows_float
                        || Column::history_join_dtype(old.dtype(), dtype)
                            .is_ok_and(|joined| joined == dtype));
                (kept, if preserves_raw { start } else { 0 })
            }
            Err(_) => {
                let total_rows = start.saturating_add(values.len());
                let total_bytes = volas_core::na_storage_bytes(dtype, start)
                    .saturating_add(values.storage_bytes());
                volas_core::admit_bytes(total_rows, total_bytes, "window column values")?;
                (Column::na_of(dtype, start)?, 0)
            }
        };
        col.append(&values)?;
        Ok((col, protected_rows))
    }
}

#[cfg(test)]
mod tests {
    use volas_core::{Column, DType, DataFrame, IndicatorOptions, VolasError};

    use super::*;

    fn sample_live(rows: usize) -> LiveFrame {
        let close = Column::f64((1..=rows).map(|i| i as f64).collect());
        let df = DataFrame::new(vec!["close".into()], vec![close], None).unwrap();
        LiveFrame::new(df).unwrap()
    }

    fn bind_ast(frame: &LiveFrame, text: &str) -> Ast {
        let parsed = crate::parse(text).unwrap();
        crate::bind_frame(&parsed, &|name| frame.frame().has_column(name)).unwrap()
    }

    #[test]
    fn from_directives_derives_max_lookback_and_rejects_empty_or_zero_window() {
        let state = WindowState::from_directives(5, ["mom:4", "ma:10", "ema:3"]).unwrap();
        assert_eq!(state.window(), 5);
        assert_eq!(state.lookback(), 10);
        assert!(matches!(
            WindowState::from_directives(5, std::iter::empty::<&str>()),
            Err(VolasError::Value(_))
        ));
        assert!(matches!(
            WindowState::from_directives(0, ["ma:3"]),
            Err(VolasError::Value(_))
        ));
    }

    #[test]
    fn check_bound_admission_enforces_history_classes() {
        let mut live = sample_live(12);
        live.set_window(WindowState::new(4, 5).unwrap());

        let within = bind_ast(&live, "mom:5");
        assert!(live.admit_bound(&within, "mom:5").is_ok());

        let past = bind_ast(&live, "mom:6");
        let rej = live.check_bound_admission(&past).unwrap_err();
        assert!(!rej.is_declared);
        assert_eq!(rej.window, 4);
        assert!(rej.reason.contains("reads 6 rows before each row, more than the 5"));

        let acc = bind_ast(&live, "ma:4");
        let rej = live.check_bound_admission(&acc).unwrap_err();
        assert!(rej.reason.contains("class-2 directive"));

        let counted = bind_ast(&live, "increase:3");
        let rej = live.check_bound_admission(&counted).unwrap_err();
        assert!(rej.reason.contains("class-3 directive"));

        let carried = bind_ast(&live, "ema:5");
        let rej = live.check_bound_admission(&carried).unwrap_err();
        assert!(rej.reason.contains("depends on every row before it"));
        let err = live.admit_bound(&carried, "ema:5").unwrap_err();
        assert!(matches!(err, VolasError::Value(ref m) if !m.contains("DataFrame(") && !m.contains("df[")));
    }

    #[test]
    fn install_window_rejects_existing_cached_column_exceeding_margin() {
        let mut live = sample_live(10);
        let ast = bind_ast(&live, "ma:8");
        live.install_computed(
            "ma:8",
            ast,
            IndicatorOptions::default(),
            &mut volas_core::MemoryBudget::host_default(),
        )
        .unwrap();

        let err = live.install_window(WindowState::new(3, 5).unwrap()).unwrap_err();
        assert!(matches!(
            err,
            VolasError::Value(ref m) if m.contains("cannot keep 'ma:8' on a windowed frame with max_lookback=5")
        ));
        assert!(live.window().is_none());

        live.install_window(WindowState::new(3, 7).unwrap()).unwrap();
        assert_eq!(live.window().unwrap().lookback(), 7);
    }

    #[test]
    fn prepare_whole_column_enforces_hidden_margin_narrowing_and_protection() {
        let df = DataFrame::new(
            vec!["exact".into(), "lossy".into(), "with_nan".into()],
            vec![
                Column::f64(vec![1.0, 2.0, 3.0, 4.0, 5.0]),
                Column::f64(vec![0.1, 2.0, 3.0, 4.0, 5.0]),
                Column::f64(vec![f64::NAN, 1.5, 2.5, 3.5, 4.5]),
            ],
            None,
        )
        .unwrap();
        let live = LiveFrame::with_window(df, WindowState::new(2, 3).unwrap()).unwrap();

        let (col, protected) = live
            .prepare_whole_column("exact", Column::f32(vec![10.0, 20.0]))
            .unwrap();
        assert_eq!(col.dtype(), DType::F32);
        assert_eq!(col.len(), 5);
        assert_eq!(protected, 3);

        let err = live
            .prepare_whole_column("lossy", Column::f32(vec![10.0, 20.0]))
            .unwrap_err();
        assert!(matches!(
            err,
            VolasError::PrecisionLoss(ref m) if m.contains("cannot assign float32 values to column 'lossy'")
        ));

        let (nan_col, nan_protected) = live
            .prepare_whole_column("with_nan", Column::f32(vec![10.0, 20.0]))
            .unwrap();
        assert_eq!(nan_col.dtype(), DType::F32);
        assert_eq!(nan_protected, 3);

        let (new_col, new_protected) = live
            .prepare_whole_column("brand_new", Column::i64(vec![7, 8]))
            .unwrap();
        assert_eq!(new_col.len(), 5);
        assert_eq!(new_protected, 0);
        assert!(!new_col.is_valid(0));
        assert!(!new_col.is_valid(2));
        assert!(new_col.is_valid(3));

        let bad_len = live
            .prepare_whole_column("exact", Column::f64(vec![1.0, 2.0, 3.0]))
            .unwrap_err();
        assert!(matches!(
            bad_len,
            VolasError::Value(ref m) if m.contains("length of values (3) does not match the window length (2)")
        ));
    }
}
