//! A frame's **continuation** as plain data: everything it carries beyond its columns
//! and index so that later rows continue the series it is part of — where its row 0
//! lies in that series, the data rows before it that its cached columns still read (the
//! lead), and each cached column's cursor, carried states and history checkpoint.
//!
//! A serializer takes a [`Continuation`] with the frame's columns across a process
//! boundary and gives it back to [`DataFrame::with_continuation`], which binds every
//! cached column again (a bound directive is opaque here and never leaves the process).
//! The memos a frame keeps to make continuing cheaper — the anchors of a history, the
//! checkpoint captured for the next drop of the head, the recycled state buffer — are
//! not part of it: the frame forms them again as it runs.

use std::sync::Arc;

use crate::column::Column;
use crate::error::{Result, VolasError};

use super::lead::Lead;
use super::{Anchors, Checkpoint, CheckpointRef, ComputedMeta, DataFrame, Directive, Reach, STALE_BY_APPEND, STALE_BY_WRITE};

/// What a cached column carries beyond its values and its directive (see
/// [`ComputedMeta`], whose fields these are).
#[derive(Clone, Debug, PartialEq)]
pub struct ComputedContinuation {
    /// The column (the canonical name of its directive).
    pub name: String,
    /// Rows `[0, valid_rows)` hold valid values.
    pub valid_rows: usize,
    /// The absolute position of the row the column's history starts at.
    pub since: usize,
    /// The absolute position of the column's first present value, once one is written.
    pub first_present: Option<usize>,
    /// The carried state and the absolute position of the row it describes.
    pub state: Option<(usize, Vec<f64>)>,
    /// The carried state as of the row before that one.
    pub state_before_last: Option<Vec<f64>>,
    /// The history before the frame's rows, for a recursion that dropped its start.
    pub checkpoint: Option<Checkpoint>,
    /// Why no checkpoint of the history could be formed, when an error prevented it.
    pub lost: Option<VolasError>,
}

/// A frame's continuation (see the module docs).
#[derive(Clone, Debug, PartialEq)]
pub struct Continuation {
    /// The absolute position of row 0 in the series the frame continues.
    pub origin: usize,
    /// Whether a column write (rather than an append) last left cached columns stale.
    pub stale_by_write: bool,
    /// The data rows just before row 0 that the cached columns read, per data column
    /// the lead holds (equal lengths); empty with none.
    pub lead: Vec<(String, Column)>,
    /// Every cached column's continuation.
    pub computed: Vec<ComputedContinuation>,
}

impl DataFrame {
    /// This frame's continuation, as plain data (see the module docs).
    pub fn continuation(&self) -> Continuation {
        let lead = match &self.lead {
            Some(lead) if lead.len() > 0 => self
                .names
                .iter()
                .filter_map(|name| Some((name.clone(), lead.rows_of(name)?)))
                .collect(),
            _ => Vec::new(),
        };
        // in column order, so the same frame always gives the same continuation
        let computed = self
            .names
            .iter()
            .filter_map(|name| Some((name, self.computed.get(name.as_str())?)))
            .map(|(name, meta)| ComputedContinuation {
                name: name.clone(),
                valid_rows: meta.valid_rows,
                since: meta.since,
                first_present: meta.first_present,
                state: meta.state.as_ref().map(|state| (meta.state_at, state.to_vec())),
                state_before_last: meta.state_before_last.as_ref().map(|state| state.to_vec()),
                checkpoint: meta.checkpoint.clone().map(CheckpointRef::into_owned),
                lost: meta.lost.clone(),
            })
            .collect();
        Continuation { origin: self.origin, stale_by_write: self.stale_by == STALE_BY_WRITE, lead, computed }
    }

    /// This frame — its columns and index as a serializer rebuilt them, no column cached
    /// yet — continuing as `continuation` says: each column it names is cached again
    /// under the directive and reach `bind` gives for its name. A continuation that does
    /// not describe this frame (a column it lacks, a cursor past its rows, a state outside
    /// them, lead columns of unequal length) is a [`VolasError::Value`], and nothing of
    /// it is kept.
    pub fn with_continuation(
        mut self,
        continuation: Continuation,
        bind: impl Fn(&str) -> Result<(Directive, Reach)>,
    ) -> Result<DataFrame> {
        let refuse = |why: String| VolasError::Value(format!("the frame's continuation is not its own: {why}"));
        let Continuation { origin, stale_by_write, lead, computed } = continuation;
        if !self.computed.is_empty() || self.origin != 0 || self.lead.is_some() {
            return Err(refuse("the frame already continues a series".into()));
        }
        let rows = lead.first().map_or(0, |(_, column)| column.len());
        if rows > origin {
            return Err(refuse(format!("{rows} rows before row 0, at position {origin}")));
        }
        let mut held: Vec<Option<Column>> = vec![None; self.names.len()];
        for (name, column) in lead {
            let position = self.column_pos(&name).filter(|_| column.len() == rows);
            let Some(position) = position.filter(|_| !computed.iter().any(|c| c.name == name)) else {
                return Err(refuse(format!("rows of \"{name}\" before row 0")));
            };
            held[position] = Some(column);
        }
        for column in computed {
            let ComputedContinuation { name, valid_rows, since, first_present, state, state_before_last, checkpoint, lost } = column;
            let end = origin.checked_add(valid_rows).filter(|_| valid_rows <= self.height && since <= origin);
            let (Some(end), true) = (end, self.has_column(&name) && !self.computed.contains_key(name.as_str())) else {
                return Err(refuse(format!("the cached column \"{name}\"")));
            };
            // a carried state describes a valid row of this frame, and the one before
            // it a row the frame holds too
            let described = state.as_ref().is_none_or(|(at, _)| (origin..end).contains(at));
            let earlier = state_before_last.is_none() || state.as_ref().is_some_and(|(at, _)| *at > origin);
            if !(described && earlier) {
                return Err(refuse(format!("the carried state of \"{name}\"")));
            }
            let (directive, reach) = bind(&name)?;
            let (state_at, state) = match state {
                Some((at, words)) => (at, Some(Arc::from(words))),
                None => (0, None),
            };
            self.computed.insert(
                Arc::from(name.as_str()),
                ComputedMeta {
                    directive,
                    reach,
                    valid_rows,
                    state,
                    state_before_last: state_before_last.map(Arc::from),
                    since,
                    state_at,
                    scratch: None,
                    checkpoint: checkpoint.map(CheckpointRef::from),
                    pending: None,
                    anchors: Anchors::default(),
                    lost,
                    first_present,
                },
            );
        }
        self.origin = origin;
        self.stale_by = if stale_by_write { STALE_BY_WRITE } else { STALE_BY_APPEND };
        self.first_computed = self.computed.keys().filter_map(|k| self.name_to_idx.get(k.as_ref()).copied()).min();
        if rows > 0 {
            self.lead = Some(Lead::holding(Arc::clone(&self.name_to_idx), held, rows));
        }
        #[cfg(debug_assertions)]
        self.debug_check();
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataframe::{History, NoReplay};

    fn reach(lookback: usize) -> Reach {
        Reach { lookback, resume: lookback, continuation: lookback, history: History::Window }
    }

    fn directive() -> Directive {
        Arc::new("bound")
    }

    /// Rows `[4, 8)` of an 8-row frame caching `m` (lookback 2): a frame with an origin,
    /// a lead, a cursor and carried states.
    fn continued() -> DataFrame {
        let mut df = DataFrame::new(
            vec!["x".into(), "m".into()],
            vec![Column::f64((0..8).map(f64::from).collect()), Column::f64(vec![f64::NAN; 8])],
            None,
        )
        .unwrap();
        df.set_computed("m", directive(), reach(2));
        df.set_computed_states("m", Some(vec![1.0, 2.0]), Some(vec![0.5]));
        df.rows(4, 8, &NoReplay)
    }

    fn rebuilt(df: &DataFrame) -> DataFrame {
        DataFrame::new(df.names().to_vec(), df.columns().to_vec(), Some((**df.index()).clone())).unwrap()
    }

    #[test]
    fn a_continuation_restores_the_origin_lead_cursor_and_states() {
        let df = continued();
        let carried = df.continuation();
        assert_eq!((carried.origin, carried.lead.len(), carried.computed.len()), (4, 1, 1));
        assert_eq!(carried.lead[0].1.len(), df.lead_rows());
        let back = rebuilt(&df).with_continuation(carried.clone(), |_| Ok((directive(), reach(2)))).unwrap();
        assert_eq!(back.continuation(), carried);
        assert_eq!((back.origin(), back.lead_rows()), (df.origin(), df.lead_rows()));
        assert!(back.is_computed("m") && !back.is_computed("x"));
        assert_eq!(back.computed_resume_state("m"), df.computed_resume_state("m"));
        assert_eq!(back.stale_cause(), None);
    }

    #[test]
    fn a_stale_cursor_and_its_cause_are_carried() {
        let mut df = continued();
        df.set_column("x", Column::f64(vec![9.0; 4])).unwrap();
        let carried = df.continuation();
        assert!(carried.stale_by_write);
        let back = rebuilt(&df).with_continuation(carried, |_| Ok((directive(), reach(2)))).unwrap();
        assert_eq!(back.stale_cause(), df.stale_cause());
        assert!(back.stale_cause().is_some());
        // a column that carries no state continues without one
        let mut stateless = df.continuation();
        (stateless.computed[0].state, stateless.computed[0].state_before_last) = (None, None);
        let back = rebuilt(&df).with_continuation(stateless.clone(), |_| Ok((directive(), reach(2)))).unwrap();
        assert_eq!((back.continuation(), back.computed_resume_state("m")), (stateless, None));
    }

    #[test]
    fn a_continuation_of_another_frame_is_refused() {
        let df = continued();
        let good = df.continuation();
        let bind = |_: &str| Ok((directive(), reach(2)));
        let refused = |change: &dyn Fn(&mut Continuation)| {
            let mut bad = good.clone();
            change(&mut bad);
            let error = rebuilt(&df).with_continuation(bad, bind).unwrap_err();
            assert!(matches!(&error, VolasError::Value(why) if why.contains("not its own")), "{error}");
        };
        refused(&|c| c.computed[0].name = "absent".into());
        refused(&|c| c.computed[0].valid_rows = 5);
        refused(&|c| c.computed[0].since = 5);
        refused(&|c| c.computed[0].state = Some((99, vec![1.0])));
        refused(&|c| c.computed[0].state = None);
        refused(&|c| c.computed.push(c.computed[0].clone()));
        refused(&|c| c.lead[0].0 = "m".into());
        refused(&|c| c.lead[0].0 = "absent".into());
        refused(&|c| c.lead.push(("x".into(), Column::f64(vec![0.0]))));
        refused(&|c| c.origin = 1);
        // a frame that already continues a series takes no other continuation
        assert!(df.clone().with_continuation(good.clone(), bind).is_err());
        // a directive that no longer binds refuses the whole frame
        let unbound = rebuilt(&df).with_continuation(good.clone(), |name| Err(VolasError::Value(name.into())));
        assert_eq!(unbound.unwrap_err(), VolasError::Value("m".into()));
    }
}
