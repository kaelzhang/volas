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

use std::collections::HashSet;
use std::sync::Arc;

use crate::column::Column;
use crate::error::{Result, VolasError};

use super::lead::{HistoryCompat, Lead};
use super::{Anchors, Checkpoint, CheckpointRef, ComputedMeta, DataFrame, Directive, Reach, StateBuffer, STALE_BY_APPEND, STALE_BY_WRITE};

/// What the directive layer admits of a restored continuation: either carried state
/// words (`state`, `state_before_last`, `checkpoint.state`) or a whole [`Checkpoint`]
/// (its state and raw-column semantics for the bound directive).
#[derive(Clone, Copy, Debug)]
pub enum Carried<'a> {
    State(&'a [f64]),
    Checkpoint(&'a Checkpoint),
}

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
    /// Number of lead rows before row 0 (`0` when no lead is held), independent of
    /// whether any data column is held in [`lead`](Self::lead). Every column in
    /// [`lead`](Self::lead) has length `lead_rows`.
    pub lead_rows: usize,
    /// The data rows just before row 0 that the cached columns read, per data column
    /// the lead holds (each of length `lead_rows`); empty when none are held.
    pub lead: Vec<(String, Column)>,
    /// Every cached column's continuation.
    pub computed: Vec<ComputedContinuation>,
}

impl Continuation {
    /// Implicit byte footprint of `lead_rows` for data columns not held in `lead`
    /// (materialized as all-missing columns on replay or slicing), or — when the
    /// frame has no data columns — the row-extent footprint of its cached columns
    /// (at least one float64 column of `lead_rows`).
    pub fn unheld_lead_bytes(
        lead_rows: usize,
        has_data_columns: bool,
        unheld_data_dtypes: impl IntoIterator<Item = crate::DType>,
        computed_dtypes: impl IntoIterator<Item = crate::DType>,
    ) -> u128 {
        if lead_rows == 0 {
            return 0;
        }
        if has_data_columns {
            unheld_data_dtypes.into_iter().fold(0u128, |sum, dt| {
                sum.saturating_add(crate::na_storage_bytes(dt, lead_rows))
            })
        } else {
            let mut count = 0usize;
            let sum = computed_dtypes.into_iter().fold(0u128, |sum, dt| {
                count += 1;
                sum.saturating_add(crate::na_storage_bytes(dt, lead_rows))
            });
            if count > 0 {
                sum
            } else {
                crate::na_storage_bytes(crate::DType::F64, lead_rows)
            }
        }
    }
}

impl DataFrame {
    /// This frame's continuation, as plain data (see the module docs).
    pub fn continuation(&self) -> Result<Continuation> {
        let (lead_rows, lead) = match &self.lead {
            Some(lead) if lead.len() > 0 => {
                lead.admit_export(&self.names)?;
                let mut out = Vec::new();
                for name in self.names.iter() {
                    if let Some(col) = lead.rows_of(name)? {
                        out.push((name.clone(), col));
                    }
                }
                (lead.len(), out)
            }
            _ => (0, Vec::new()),
        };
        let states = self.computed.values().flat_map(|meta| meta.state.iter().chain(&meta.state_before_last));
        let checkpoint_bytes = self.computed.values().filter_map(|meta| meta.checkpoint.as_ref())
            .map(|point| point.raw_copy_bytes()).sum::<u128>();
        let snapshot_bytes = states.clone().map(StateBuffer::snapshot_bytes).sum::<u128>() + checkpoint_bytes;
        let resident = self.computed.values().map(ComputedMeta::state_bytes).sum::<u128>();
        let mut workspace = crate::materialization::StateWorkspace::admit(
            "continuation snapshots", resident, snapshot_bytes, &mut crate::MemoryBudget::host_default(),
        )?;
        // in column order, so the same frame always gives the same continuation
        let computed = self
            .names
            .iter()
            .filter_map(|name| Some((name, self.computed.get(name.as_str())?)))
            .map(|(name, meta)| -> Result<_> {
                Ok(ComputedContinuation {
                    name: name.clone(),
                    valid_rows: meta.valid_rows,
                    since: meta.since,
                    first_present: meta.first_present,
                    state: meta.state.as_ref().map(|state| state.snapshot_vec(&mut workspace).map(|words| (meta.state_at, words.into_owned()))).transpose()?,
                    state_before_last: meta.state_before_last.as_ref().map(|state| state.snapshot_vec(&mut workspace).map(super::StateSnapshot::into_owned)).transpose()?,
                    checkpoint: meta.checkpoint.as_ref().map(|point| point.copy_in(&mut workspace)).transpose()?,
                    lost: meta.lost.clone(),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Continuation { origin: self.origin, stale_by_write: self.stale_by == STALE_BY_WRITE, lead_rows, lead, computed })
    }

    /// This frame — its columns and index as a serializer rebuilt them, no column cached
    /// yet — continuing as `continuation` says: each column it names is cached again
    /// under the directive and reach `bind` gives for its name. The continuation crossed
    /// a process boundary, so it is admitted here — the one admission of a restored
    /// continuation — before anything is sized or indexed by it: a continuation that does
    /// not describe this frame (a column it lacks, a cursor past its rows, a state or a
    /// first present value outside them, positions past 2^53 — what a state word carries
    /// exactly —, lead rows of a column given twice, of unequal length or of a dtype their
    /// column cannot follow, a checkpoint outside the column's history and rows, raw
    /// checkpoint rows of unequal or impossible length, or of columns other than the data
    /// columns, each once, in a dtype the column continues), or state words `admits`
    /// refuses for the bound directive, is a [`VolasError::Value`] naming the field, and
    /// nothing of it is kept.
    pub fn with_continuation(
        mut self,
        continuation: Continuation,
        bind: impl Fn(&str) -> Result<(Directive, Reach)>,
        admits: impl Fn(&Directive, Carried<'_>) -> bool,
    ) -> Result<DataFrame> {
        let refuse = |why: String| VolasError::Value(format!("the frame's continuation is not its own: {why}"));
        let Continuation { origin, stale_by_write, lead_rows, lead, computed } = continuation;
        if !self.computed.is_empty() || self.origin != 0 || self.lead.is_some() {
            return Err(refuse("the frame already continues a series".into()));
        }
        if lead_rows > origin {
            return Err(refuse(format!("{lead_rows} rows before row 0, at position {origin}")));
        }
        if lead_rows == 0 && !lead.is_empty() {
            return Err(refuse(format!("rows of \"{}\" before row 0", lead[0].0)));
        }
        // Cached state words must also carry every position exactly (at most 2^53).
        // Data-only frames use integer positions throughout.
        let held_end = crate::index::admit_origin(origin, self.height, !computed.is_empty())
            .map_err(|_| refuse(format!("{} rows at position {origin}", self.height)))?;
        // the frame's data columns: those no cached column names
        let data: HashSet<String> = {
            let computed_names: HashSet<&str> = computed.iter().map(|c| c.name.as_str()).collect();
            self.names.iter().filter(|n| !computed_names.contains(n.as_str())).cloned().collect()
        };
        let mut held: Vec<Option<Column>> = vec![None; self.names.len()];
        for (name, column) in lead {
            let position = self.column_pos(&name).filter(|&at| column.len() == lead_rows && data.contains(&name) && held[at].is_none());
            let Some(position) = position else {
                return Err(refuse(format!("rows of \"{name}\" before row 0")));
            };
            held[position] = Some(column);
        }
        if lead_rows > 0 {
            let unheld = Continuation::unheld_lead_bytes(
                lead_rows,
                !data.is_empty(),
                self.names.iter().enumerate()
                    .filter(|&(i, name)| held[i].is_none() && data.contains(name))
                    .map(|(i, _)| self.columns[i].dtype()),
                self.names.iter().enumerate()
                    .filter(|&(_, name)| !data.contains(name))
                    .map(|(i, _)| self.columns[i].dtype()),
            );
            crate::admit_bytes(lead_rows, unheld, "lead rows")?;
            crate::admit_rows(lead_rows)?;
        }
        // Admit lead and every raw warm-up checkpoint together against the visible columns
        // through the single history-compatibility owner before installing any state.
        let mut bound = Vec::with_capacity(computed.len());
        {
            let mut history: Vec<HistoryCompat<'_>> = self.columns.iter().map(HistoryCompat::of).collect();
            if lead_rows > 0 {
                for (pos, lead_col) in held.iter().enumerate() {
                    if let Some(column) = lead_col {
                        let name = &self.names[pos];
                        history[pos]
                            .admit(column)
                            .map_err(|e| refuse(format!("\"lead\" rows of \"{name}\": {e}")))?;
                    }
                }
            }
            let mut seen_computed: HashSet<&str> = HashSet::with_capacity(computed.len());
            let mut unbacked_raw_bytes = 0u128;
            for column in &computed {
                let name = column.name.as_str();
                if column.valid_rows > self.height
                    || column.since > origin
                    || !self.has_column(name)
                    || !seen_computed.insert(name)
                {
                    return Err(refuse(format!("the cached column \"{name}\"")));
                }
                let end = origin + column.valid_rows;
                // a carried state describes a valid row of this frame, and the one before
                // it a row the frame holds too
                let described = column.state.as_ref().is_none_or(|(at, _)| (origin..end).contains(at));
                let earlier = column.state_before_last.is_none() || column.state.as_ref().is_some_and(|(at, _)| *at > origin);
                if !(described && earlier) {
                    return Err(refuse(format!("the carried state of \"{name}\"")));
                }
                let (directive, reach) = bind(name)?;
                let field = |field: &str| refuse(format!("\"{field}\" of the cached column \"{name}\""));
                // the first present value: a row of the column's history the frame holds
                if column.first_present.is_some_and(|at| at < column.since || at >= held_end) {
                    return Err(field("first_present"));
                }
                if column.state.as_ref().is_some_and(|(_, words)| !admits(&directive, Carried::State(words))) {
                    return Err(field("state"));
                }
                if column.state_before_last.as_deref().is_some_and(|words| !admits(&directive, Carried::State(words))) {
                    return Err(field("state_before_last"));
                }
                if column.checkpoint.is_some() && column.lost.is_some() {
                    return Err(field("lost"));
                }
                if let Some(point) = &column.checkpoint {
                    // the last row of the history it covers: in the history, at most the
                    // frame's last row (a replay continues from the row after it)
                    if point.at < column.since || point.at >= held_end {
                        return Err(field("checkpoint.at"));
                    }
                    if point.state.as_deref().is_some_and(|words| !admits(&directive, Carried::State(words))) {
                        return Err(field("checkpoint.state"));
                    }
                    // structural checks on raw rows: alike, no more than the history up to
                    // `point.at`, of distinct data columns, compatible with the visible column,
                    // the lead, and every other retained raw checkpoint; semantic admission
                    // (state vs raw, exact columns read) lives in `admits`
                    let structural = match point.state {
                        Some(_) => point.raw_rows == 0 && point.raw.is_empty(),
                        None => {
                            let mut seen = HashSet::with_capacity(point.raw.len());
                            point.raw_rows > 0
                                && point.raw_rows <= point.at - column.since + 1
                                && point.raw.iter().all(|(col_name, col)| {
                                    col.len() == point.raw_rows
                                        && data.contains(col_name)
                                        && seen.insert(col_name.as_str())
                                        && self.column_pos(col_name).is_some_and(|pos| history[pos].admit(col).is_ok())
                                })
                        }
                    };
                    if !structural || !admits(&directive, Carried::Checkpoint(point)) {
                        return Err(field("checkpoint.raw"));
                    }
                    if point.state.is_none() && point.raw.is_empty() {
                        unbacked_raw_bytes = unbacked_raw_bytes
                            .saturating_add(Checkpoint::unbacked_raw_bytes(point.raw_rows));
                        crate::admit_bytes(point.raw_rows, unbacked_raw_bytes, "checkpoint raw rows")?;
                    }
                }
                bound.push((directive, reach));
            }
        }
        // A restored cache changes which columns a fold layout may write.
        if !computed.is_empty() { Arc::make_mut(&mut self.names); }
        let mut restored = crate::seeded_hash::SeededHashMap::with_capacity_and_hasher(computed.len(), Default::default());
        for (column, (directive, reach)) in computed.into_iter().zip(bound) {
            let ComputedContinuation { name, valid_rows, since, first_present, state, state_before_last, checkpoint, lost } = column;
            let (state_at, state) = match state {
                Some((at, words)) => (at, Some(words)),
                None => (0, None),
            };
            let [state, state_before_last] = StateBuffer::word_pair([state, state_before_last], 0)?;
            restored.insert(
                Arc::from(name.as_str()),
                ComputedMeta {
                    directive,
                    reach,
                    valid_rows,
                    state,
                    state_before_last,
                    since,
                    state_at,
                    scratch: None,
                    checkpoint: checkpoint.map(CheckpointRef::try_from).transpose()?,
                    pending: None,
                    anchors: Anchors::default(),
                    lost,
                    first_present,
                },
            );
        }
        self.replace_computed(restored);
        self.origin = origin;
        self.stale_by = if stale_by_write { STALE_BY_WRITE } else { STALE_BY_APPEND };
        self.first_computed = self.computed.keys().filter_map(|k| self.name_to_idx.get(k.as_ref()).copied()).min();
        if lead_rows > 0 {
            self.lead = Some(Lead::holding(Arc::clone(&self.name_to_idx), held, lead_rows));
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
        df.set_computed("m", directive(), reach(2)).unwrap();
        df.set_computed_states("m", Some(vec![1.0, 2.0]), Some(vec![0.5])).unwrap();
        df.rows(4, 8, &NoReplay).unwrap()
    }

    /// The directive layer's admission, for a directive of these tests: any words or checkpoint.
    fn admit(_: &Directive, _: Carried<'_>) -> bool {
        true
    }

    fn rebuilt(df: &DataFrame) -> DataFrame {
        DataFrame::new(df.names().to_vec(), df.columns().to_vec(), Some((**df.index()).clone())).unwrap()
    }

    fn round_trip_role_change(df: &DataFrame) -> Continuation {
        let carried = df.continuation().unwrap();
        let bind = |name: &str| {
            let meta = &df.computed[name];
            Ok((Arc::clone(&meta.directive), meta.reach))
        };
        let back = rebuilt(df).with_continuation(carried.clone(), bind, admit).unwrap();
        assert!(back.equals(df));
        assert_eq!(back.continuation().unwrap(), carried);
        carried
    }

    fn mark_role_change(df: &mut DataFrame, install: bool) -> Result<()> {
        if install {
            df.set_computed_column("x", Column::f64(vec![10.0, 11.0, 12.0, 13.0]), directive(), reach(2))
        } else {
            df.set_computed("x", directive(), reach(2))
        }
    }

    fn releases_only_its_raw_lead(install: bool) {
        let mut source = rebuilt(&continued());
        source.set_column("peer", Column::f64(vec![20.0, 21.0, 22.0, 23.0])).unwrap();
        let mut carried = continued().continuation().unwrap();
        // The three retained rows for each input distinguish which column is released.
        let peer = Column::f64(vec![17.0, 18.0, 19.0]);
        carried.lead.push(("peer".into(), peer.clone()));
        let checkpoint = Checkpoint::with_raw(3, 2, vec![("peer".into(), Column::f64(vec![18.0, 19.0]))]);
        carried.computed[0].checkpoint = Some(checkpoint.clone());
        let mut df = source.with_continuation(carried, |_| Ok((directive(), reach(2))), admit).unwrap();
        mark_role_change(&mut df, install).unwrap();
        let saved = round_trip_role_change(&df);
        assert!(df.is_computed("x") && df.is_computed("m"));
        assert_eq!(saved.lead, [("peer".into(), peer.clone())]);
        assert_eq!(df.computed_checkpoint("m"), Some(&checkpoint));

        df.set_column("x", Column::f64(vec![30.0, 31.0, 32.0, 33.0])).unwrap();
        let saved = round_trip_role_change(&df);
        assert!(!df.is_computed("x") && df.is_computed("m"));
        assert_eq!(saved.lead, [("peer".into(), peer)]);
        assert_eq!(df.computed_checkpoint("m"), Some(&checkpoint));
    }

    #[test]
    fn marking_a_computed_role_releases_only_its_raw_lead() {
        releases_only_its_raw_lead(false);
    }

    #[test]
    fn installing_a_computed_role_releases_only_its_raw_lead() {
        releases_only_its_raw_lead(true);
    }

    fn refuses_a_retained_raw_operand_atomically(install: bool) {
        let mut carried = with_checkpoint(3, vec![("x".into(), Column::f64(vec![2.0, 3.0]))]);
        // No lead can mask a failure caused by the checkpoint itself.
        carried.lead_rows = 0;
        carried.lead.clear();
        let source = rebuilt(&continued()).with_continuation(carried.clone(), |_| Ok((directive(), reach(2))), admit).unwrap();
        let mut df = source.clone();
        let names = Arc::clone(df.names_arc());
        let rejected = mark_role_change(&mut df, install);
        let saved = round_trip_role_change(&df);
        assert!(matches!(rejected, Err(VolasError::Value(_))));
        assert!(df.equals(&source) && Arc::ptr_eq(df.names_arc(), &names));
        assert_eq!(saved, carried);
    }

    #[test]
    fn marking_a_computed_role_refuses_a_retained_raw_operand_atomically() {
        refuses_a_retained_raw_operand_atomically(false);
    }

    #[test]
    fn installing_a_computed_role_refuses_a_retained_raw_operand_atomically() {
        refuses_a_retained_raw_operand_atomically(true);
    }

    #[test]
    fn a_pending_raw_operand_cannot_become_computed_before_its_checkpoint_is_published() {
        let mut df = continued();
        let point = Checkpoint::with_raw(3, 2, vec![("x".into(), Column::f64(vec![2.0, 3.0]))]);
        df.set_computed_pending("m", Some(point.clone())).unwrap();
        let rejected = df.set_computed("x", directive(), reach(2));
        assert_eq!(df.take_computed_pending("m", 3).unwrap(), Some(point));
        assert!(matches!(rejected, Err(VolasError::Value(_))));
        round_trip_role_change(&df);
    }

    fn anchored_role_frame() -> DataFrame {
        let mut df = rebuilt(&continued());
        df.set_computed("m", directive(), Reach { history: History::Carried, ..reach(2) }).unwrap();
        df
    }

    #[test]
    fn a_raw_anchor_cannot_become_an_invalid_boundary_after_a_role_change() {
        let mut df = anchored_role_frame();
        let point = Checkpoint::with_raw(1, 2, vec![("x".into(), Column::f64(vec![4.0, 5.0]))]);
        let anchors = df.computed_anchors("m").unwrap();
        anchors.keep(Checkpoint::with_state(0, vec![4.0].try_into().unwrap())).unwrap();
        let first_bank = anchors.nearest(0).unwrap();
        anchors.keep(point.clone()).unwrap();
        assert_eq!(first_bank.at, 0);
        let rejected = df.set_computed("x", directive(), reach(2));
        let slice = df.rows(2, 4, &NoReplay).unwrap();
        round_trip_role_change(&slice);
        assert_eq!(slice.computed_checkpoint("m"), Some(&point));
        assert!(matches!(rejected, Err(VolasError::Value(_))));
    }

    #[test]
    fn marking_a_computed_role_keeps_existing_anchors_and_detaches_later_publications() {
        let mut df = anchored_role_frame();
        let publisher = df.computed_anchors("m").unwrap();
        let state = Checkpoint::with_state(0, vec![4.0].try_into().unwrap());
        publisher.keep(state.clone()).unwrap();
        df.set_computed("x", directive(), reach(2)).unwrap();
        // A different owner of the old history can still publish a raw checkpoint.
        publisher.keep(Checkpoint::with_raw(1, 2, vec![("x".into(), Column::f64(vec![4.0, 5.0]))])).unwrap();
        let slice = df.rows(2, 4, &NoReplay).unwrap();
        round_trip_role_change(&slice);
        assert_eq!(slice.computed_checkpoint("m"), Some(&state));
    }

    #[test]
    fn a_computed_column_made_data_has_no_raw_rows_from_its_computed_lifetime() {
        for write_cells in [false, true] {
            let mut df = continued();
            if write_cells {
                df.check_writes(vec![crate::dataframe::CellWrite {
                    col: 1, rows: vec![0], values: Column::f64(vec![9.0]),
                }]).unwrap().land();
            } else {
                df.set_column("m", Column::f64(vec![9.0; 4])).unwrap();
            }
            let saved = round_trip_role_change(&df);
            assert!(!df.is_computed("m"));
            assert_eq!(df.column("m").unwrap().as_f64().unwrap()[0], 9.0);
            assert_eq!(saved.lead_rows, 0);
            assert!(saved.computed.is_empty());
        }
    }

    #[test]
    fn dropping_a_directive_or_renaming_its_raw_input_restores_the_resulting_series() {
        let df = continued();
        let dropped = df.drop_columns(&["m".into()], |_, _| true).unwrap();
        let saved = round_trip_role_change(&dropped);
        assert_eq!((dropped.names(), saved.origin, saved.lead_rows), (&["x".to_string()][..], 4, 0));
        assert!(saved.computed.is_empty());

        let renamed = df.rename(&[("x".into(), "m".into())].into_iter().collect()).unwrap();
        let saved = round_trip_role_change(&renamed);
        assert_eq!((renamed.names(), saved.origin, saved.lead_rows), (&["m".to_string()][..], 0, 0));
        assert!(saved.computed.is_empty());
        assert_eq!(renamed.column("m").unwrap(), df.column("x").unwrap());
    }

    #[test]
    fn a_continuation_restores_the_origin_lead_cursor_and_states() {
        let df = continued();
        let carried = df.continuation().unwrap();
        assert_eq!((carried.origin, carried.lead_rows, carried.lead.len(), carried.computed.len()), (4, df.lead_rows(), 1, 1));
        assert_eq!(carried.lead[0].1.len(), df.lead_rows());
        let back = rebuilt(&df).with_continuation(carried.clone(), |_| Ok((directive(), reach(2))), admit).unwrap();
        assert_eq!(back.continuation().unwrap(), carried);
        assert_eq!((back.origin(), back.lead_rows()), (df.origin(), df.lead_rows()));
        assert!(back.is_computed("m") && !back.is_computed("x"));
        assert_eq!(back.computed_resume_state("m"), df.computed_resume_state("m"));
        assert_eq!(back.stale_cause(), None);
    }

    #[test]
    fn a_stale_cursor_and_its_cause_are_carried() {
        let mut df = continued();
        df.set_column("x", Column::f64(vec![9.0; 4])).unwrap();
        let carried = df.continuation().unwrap();
        assert!(carried.stale_by_write);
        let back = rebuilt(&df).with_continuation(carried, |_| Ok((directive(), reach(2))), admit).unwrap();
        assert_eq!(back.stale_cause(), df.stale_cause());
        assert!(back.stale_cause().is_some());
        // a column that carries no state continues without one
        let mut stateless = df.continuation().unwrap();
        (stateless.computed[0].state, stateless.computed[0].state_before_last) = (None, None);
        let back = rebuilt(&df).with_continuation(stateless.clone(), |_| Ok((directive(), reach(2))), admit).unwrap();
        assert_eq!((back.continuation().unwrap(), back.computed_resume_state("m")), (stateless, None));
    }

    #[test]
    fn a_continuation_of_another_frame_is_refused() {
        let df = continued();
        let good = df.continuation().unwrap();
        let bind = |_: &str| Ok((directive(), reach(2)));
        let refused = |change: &dyn Fn(&mut Continuation)| {
            let mut bad = good.clone();
            change(&mut bad);
            let error = rebuilt(&df).with_continuation(bad, bind, admit).unwrap_err();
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
        refused(&|c| c.origin = usize::MAX);
        // a column's rows before row 0 given twice: the lead holds one run per column
        refused(&|c| c.lead.push(c.lead[0].clone()));
        // positions a state word cannot carry exactly: past 2^53 (`F64_EXACT_INT`)
        refused(&|c| {
            c.origin = crate::numeric::F64_EXACT_INT as usize - 2;
            c.computed[0].since = c.origin;
            c.computed[0].state = None;
            c.computed[0].state_before_last = None;
        });
        // the first present value outside the column's history and the frame's rows
        refused(&|c| c.computed[0].first_present = Some(8));
        refused(&|c| { c.computed[0].since = 3; c.computed[0].first_present = Some(2) });
        // a frame that already continues a series takes no other continuation
        assert!(df.clone().with_continuation(good.clone(), bind, admit).is_err());
        // a directive that no longer binds refuses the whole frame
        let unbound = rebuilt(&df).with_continuation(good.clone(), |name| Err(VolasError::Value(name.into())), admit);
        assert_eq!(unbound.unwrap_err(), VolasError::Value("m".into()));
    }

    /// `continued` with a checkpoint of its history up to `at` holding `raw` rows.
    fn with_checkpoint(at: usize, raw: Vec<(String, Column)>) -> Continuation {
        let raw_rows = raw.first().map_or(0, |(_, column)| column.len());
        let mut carried = continued().continuation().unwrap();
        carried.computed[0].checkpoint = Some(Checkpoint::with_raw(at, raw_rows, raw));
        carried
    }

    #[test]
    fn a_checkpoint_outside_the_history_and_the_rows_or_of_other_raw_rows_is_refused() {
        let df = continued();
        let bind = |_: &str| Ok((directive(), reach(2)));
        let rows = |n: usize| Column::f64(vec![1.0; n]);
        let read = |carried: Continuation| rebuilt(&df).with_continuation(carried, bind, admit);
        // the history's first row to the frame's last ([0, 8)), raw rows up to it
        for at in [0, 7] {
            assert!(read(with_checkpoint(at, vec![("x".into(), rows(at + 1))])).is_ok(), "{at}");
        }
        for (at, raw, field) in [
            (8, vec![], "checkpoint.at"),
            (usize::MAX, vec![], "checkpoint.at"),
            (3, vec![("x".into(), rows(5))], "checkpoint.raw"),
            (3, vec![("x".into(), rows(2)), ("x".into(), rows(1))], "checkpoint.raw"),
            // the raw rows of data columns: each once, of a dtype its column continues
            (3, vec![("x".into(), rows(2)), ("x".into(), rows(2))], "checkpoint.raw"),
            (3, vec![("m".into(), rows(2))], "checkpoint.raw"),
            (3, vec![("absent".into(), rows(2))], "checkpoint.raw"),
            (3, vec![("x".into(), Column::str_with(vec!["a".to_string(); 2], crate::Validity::dense()).unwrap())], "checkpoint.raw"),
        ] {
            let error = read(with_checkpoint(at, raw)).unwrap_err();
            assert!(matches!(&error, VolasError::Value(why) if why.contains(&format!("\"{field}\" of the cached column \"m\""))), "{error}");
        }
    }

    #[test]
    fn raw_checkpoint_rows_and_visible_rows_share_a_lossless_dtype() {
        let inexact = (1_i64 << 53) + 1;
        let df = continued();
        let bind = |_: &str| Ok((directive(), reach(2)));
        for (raw, visible, accepted) in [
            (Column::i64(vec![inexact; 2]), Column::f64(vec![1.; 4]), false),
            (Column::f64(vec![1.; 2]), Column::i64(vec![inexact; 4]), false),
            (Column::i64(vec![inexact; 2]), Column::i64(vec![inexact; 4]), true),
        ] {
            let mut frame = rebuilt(&df);
            frame.set_column("x", visible).unwrap();
            let mut carried = with_checkpoint(3, vec![("x".into(), raw)]);
            carried.lead_rows = 0;
            carried.lead.clear();
            let result = frame.with_continuation(carried, bind, admit);
            if accepted {
                assert!(result.is_ok(), "{result:?}");
            } else {
                assert!(matches!(result, Err(VolasError::Value(why)) if why.contains("checkpoint.raw")));
            }
        }
    }

    /// A lookback past every position (a period no series meets) is never warm, from a
    /// history that starts anywhere: the sum saturates, never wraps.
    #[test]
    fn a_lookback_past_every_row_is_never_warm() {
        let df = continued();
        let mut carried = df.continuation().unwrap();
        carried.computed[0].since = 3;
        let back = rebuilt(&df).with_continuation(carried, |_| Ok((directive(), reach(usize::MAX))), admit).unwrap();
        let (_, meta) = &back.computed_columns()[0];
        assert!(!meta.warm(back.origin()));
    }

    #[test]
    fn state_words_the_directive_does_not_admit_name_their_field() {
        let df = continued();
        let bind = |_: &str| Ok((directive(), reach(2)));
        let mut carried = df.continuation().unwrap();
        carried.computed[0].checkpoint = Some(Checkpoint::with_state(5, vec![3.0].try_into().unwrap()));
        // the directive layer refuses words holding a 3, here
        let admits = |_: &Directive, carried: Carried<'_>| !matches!(carried, Carried::State(words) if words.contains(&3.0));
        assert!(rebuilt(&df).with_continuation(carried.clone(), bind, admit).is_ok());
        for (field, words) in [("state", vec![1.0, 3.0]), ("state_before_last", vec![3.0]), ("checkpoint.state", vec![1.0])] {
            let mut bad = carried.clone();
            let column = &mut bad.computed[0];
            match field {
                "state" => column.state.as_mut().unwrap().1 = words,
                "state_before_last" => column.state_before_last = Some(words),
                _ => (column.state.as_mut().unwrap().1, column.state_before_last) = (words, Some(vec![1.0])),
            }
            let error = rebuilt(&df).with_continuation(bad, bind, admits).unwrap_err();
            assert!(matches!(&error, VolasError::Value(why) if why.contains(&format!("\"{field}\" of"))), "{error}");
        }
    }

    #[test]
    fn lead_rows_their_column_cannot_follow_are_refused() {
        let df = continued();
        let bind = |_: &str| Ok((directive(), reach(2)));
        let mut carried = df.continuation().unwrap();
        let rows = carried.lead[0].1.len();
        carried.lead[0].1 = Column::str_with(vec!["a".to_string(); rows], crate::Validity::dense()).unwrap();
        let error = rebuilt(&df).with_continuation(carried.clone(), bind, admit).unwrap_err();
        assert!(matches!(&error, VolasError::Value(why) if why.contains("\"lead\" rows of \"x\"")), "{error}");
        // integer rows before a float column read in their common dtype
        carried.lead[0].1 = Column::i64_with(vec![1; rows], crate::Validity::dense()).unwrap();
        assert!(rebuilt(&df).with_continuation(carried, bind, admit).is_ok());
    }

    #[test]
    fn checkpoint_and_lost_are_mutually_exclusive_and_checkpoint_admits_runs() {
        let df = continued();
        let bind = |_: &str| Ok((directive(), reach(2)));
        let mut carried = df.continuation().unwrap();
        carried.computed[0].checkpoint = Some(Checkpoint::with_state(5, vec![1.0].try_into().unwrap()));
        carried.computed[0].lost = Some(VolasError::Value("gone".into()));
        let error = rebuilt(&df).with_continuation(carried.clone(), bind, admit).unwrap_err();
        assert!(matches!(&error, VolasError::Value(why) if why.contains("\"lost\" of")), "{error}");

        carried.computed[0].lost = None;
        let reject_cp = |_: &Directive, c: Carried<'_>| matches!(c, Carried::State(_));
        let error = rebuilt(&df).with_continuation(carried, bind, reject_cp).unwrap_err();
        assert!(matches!(&error, VolasError::Value(why) if why.contains("\"checkpoint.raw\" of")), "{error}");
    }

    #[test]
    fn raw_checkpoint_and_lead_are_admitted_together_before_installing_state() {
        let inexact = (1_i64 << 53) + 1;
        let bind = |_: &str| Ok((directive(), reach(2)));
        let base_frame = || {
            DataFrame::new(
                vec!["x".into(), "m".into(), "n".into()],
                vec![Column::i64(vec![1, 2, 3, 4]), Column::f64(vec![f64::NAN; 4]), Column::f64(vec![f64::NAN; 4])],
                None,
            ).unwrap()
        };
        let mut template = continued().continuation().unwrap();
        let mut second = template.computed[0].clone();
        second.name = "n".into();
        template.computed.push(second);

        // Both cross-conflict directions between lead and checkpoint.raw (f64 and f32) are refused.
        for (lead_col, raw_col) in [
            (Column::i64(vec![inexact; 2]), Column::f64(vec![1.0; 2])),
            (Column::f64(vec![1.0; 2]), Column::i64(vec![inexact; 2])),
            (Column::f32(vec![1.0; 2]), Column::i64(vec![inexact; 2])),
        ] {
            let mut bad = template.clone();
            bad.lead_rows = 2;
            bad.lead = vec![("x".into(), lead_col)];
            bad.computed[0].checkpoint = Some(Checkpoint::with_raw(3, 2, vec![("x".into(), raw_col)]));
            let error = base_frame().with_continuation(bad, bind, admit).unwrap_err();
            assert!(matches!(&error, VolasError::Value(why) if why.contains("\"checkpoint.raw\" of")), "{error}");
        }

        // Cross-conflict between two raw checkpoints on the same column (with empty lead) is refused.
        for (raw0, raw1) in [
            (Column::i64(vec![inexact; 2]), Column::f64(vec![1.0; 2])),
            (Column::f64(vec![1.0; 2]), Column::i64(vec![inexact; 2])),
        ] {
            let mut bad = template.clone();
            bad.lead_rows = 0;
            bad.lead.clear();
            bad.computed[0].checkpoint = Some(Checkpoint::with_raw(3, 2, vec![("x".into(), raw0)]));
            bad.computed[1].checkpoint = Some(Checkpoint::with_raw(3, 2, vec![("x".into(), raw1)]));
            let error = base_frame().with_continuation(bad, bind, admit).unwrap_err();
            assert!(matches!(&error, VolasError::Value(why) if why.contains("\"checkpoint.raw\" of")), "{error}");
        }

        // Visible vs lead inexact conflicts in both directions report the lead field.
        for (vis, lead_col) in [
            (Column::i64(vec![inexact; 4]), Column::f64(vec![1.0; 2])),
            (Column::f64(vec![1.0; 4]), Column::i64(vec![inexact; 2])),
        ] {
            let mut frame = base_frame();
            frame.set_column("x", vis).unwrap();
            let mut bad = template.clone();
            bad.lead_rows = 2;
            bad.lead = vec![("x".into(), lead_col)];
            let error = frame.with_continuation(bad, bind, admit).unwrap_err();
            assert!(matches!(&error, VolasError::Value(why) if why.contains("\"lead\" rows of \"x\"")), "{error}");
        }

        // All-integer (with inexact i64) and exact-i64 + float combinations remain admitted.
        for (lead_col, raw_col) in [
            (Column::i64(vec![inexact; 2]), Column::i64(vec![inexact; 2])),
            (Column::i64(vec![1, 2]), Column::f64(vec![1.0; 2])),
        ] {
            let mut ok = template.clone();
            ok.lead_rows = 2;
            ok.lead = vec![("x".into(), lead_col)];
            ok.computed[0].checkpoint = Some(Checkpoint::with_raw(3, 2, vec![("x".into(), raw_col)]));
            assert!(base_frame().with_continuation(ok, bind, admit).is_ok());
        }
    }

    #[test]
    fn zero_column_raw_checkpoint_preserves_and_validates_row_extent() {
        let df = continued();
        let bind = |_: &str| Ok((directive(), reach(2)));
        let read = |cp: Checkpoint| {
            let mut carried = df.continuation().unwrap();
            carried.computed[0].checkpoint = Some(cp);
            rebuilt(&df).with_continuation(carried, bind, admit)
        };
        // Legal zero-column raw checkpoint preserves its row count independently of raw columns.
        let restored = read(Checkpoint::with_raw(3, 4, vec![])).unwrap();
        let cp = restored.computed_checkpoint("m").unwrap();
        assert_eq!((cp.at, cp.raw_rows, cp.raw.len()), (3, 4, 0));
        assert_eq!(cp.raw_span(), Some((0, 4)));
        assert!(Checkpoint::with_state(3, vec![1.0].try_into().unwrap()).raw_span().is_none());
        assert!(Checkpoint::with_raw(3, 0, vec![]).raw_span().is_none());

        // Zero extent, oversized extent, state+raw_rows, and column length mismatch are all refused.
        for bad in [
            Checkpoint::with_raw(3, 0, vec![]),
            Checkpoint::with_raw(3, 5, vec![]),
            Checkpoint { at: 3, state: Some(vec![1.0].try_into().unwrap()), raw_rows: 1, raw: vec![] },
            Checkpoint::with_raw(3, 3, vec![("x".into(), Column::f64(vec![1.0; 2]))]),
        ] {
            let error = read(bad).unwrap_err();
            assert!(matches!(&error, VolasError::Value(why) if why.contains("\"checkpoint.raw\" of")), "{error}");
        }
    }

    #[test]
    fn zero_data_column_continuation_preserves_lead_row_extent() {
        let mut df = DataFrame::new(vec!["m".into()], vec![Column::f64(vec![1.0; 8])], None).unwrap();
        df.set_computed("m", directive(), reach(2)).unwrap();
        let sliced = df.rows(5, 8, &NoReplay).unwrap();
        assert_eq!((sliced.origin(), sliced.lead_rows()), (5, 3));
        let carried = sliced.continuation().unwrap();
        assert_eq!(carried.lead_rows, 3);
        assert!(carried.lead.is_empty());
        let restored = rebuilt(&sliced)
            .with_continuation(carried.clone(), |_| Ok((directive(), reach(2))), admit)
            .unwrap();
        assert_eq!((restored.origin(), restored.lead_rows()), (5, 3));
        assert_eq!(restored.continuation().unwrap(), carried);

        // Oversized lead_rows with no columns, zero lead_rows with non-empty lead, and
        // column-length mismatch against lead_rows are all refused.
        let mut over = carried;
        over.lead_rows = 6;
        let err = rebuilt(&sliced).with_continuation(over, |_| Ok((directive(), reach(2))), admit).unwrap_err();
        assert!(matches!(&err, VolasError::Value(why) if why.contains("6 rows before row 0, at position 5")), "{err}");

        let with_x = continued();
        let mut zero_with_col = with_x.continuation().unwrap();
        zero_with_col.lead_rows = 0;
        let err = rebuilt(&with_x).with_continuation(zero_with_col, |_| Ok((directive(), reach(2))), admit).unwrap_err();
        assert!(matches!(&err, VolasError::Value(why) if why.contains("rows of \"x\" before row 0")), "{err}");

        let mut mismatch = with_x.continuation().unwrap();
        mismatch.lead_rows = 2;
        let err = rebuilt(&with_x).with_continuation(mismatch, |_| Ok((directive(), reach(2))), admit).unwrap_err();
        assert!(matches!(&err, VolasError::Value(why) if why.contains("rows of \"x\" before row 0")), "{err}");
    }

    #[test]
    fn zero_column_raw_checkpoint_exceeding_host_memory_is_refused() {
        let bind = |_: &str| Ok((directive(), reach(2)));
        let host = crate::host_memory() as usize;
        let over = host / std::mem::size_of::<f64>() + 1;
        let half = host / (2 * std::mem::size_of::<f64>()) + 1;

        // Single zero-column raw warm-up checkpoint past physical memory.
        let one = DataFrame::new(
            vec!["x".into(), "m".into()],
            vec![Column::f64(vec![1.0]), Column::f64(vec![1.0])],
            None,
        ).unwrap();
        let single = Continuation {
            origin: over,
            stale_by_write: false,
            lead_rows: 0,
            lead: vec![],
            computed: vec![ComputedContinuation {
                name: "m".into(),
                valid_rows: 1,
                since: 0,
                first_present: None,
                state: None,
                state_before_last: None,
                checkpoint: Some(Checkpoint::with_raw(over - 1, over, vec![])),
                lost: None,
            }],
        };
        let err = one.with_continuation(single, bind, admit).unwrap_err();
        assert!(matches!(&err, VolasError::Memory(msg) if msg.contains("checkpoint raw rows")), "{err}");

        // Two zero-column raw checkpoints that each fit alone but cumulatively exceed host memory.
        let two = DataFrame::new(
            vec!["x".into(), "m1".into(), "m2".into()],
            vec![Column::f64(vec![1.0]); 3],
            None,
        ).unwrap();
        let pair = Continuation {
            origin: half,
            stale_by_write: false,
            lead_rows: 0,
            lead: vec![],
            computed: ["m1", "m2"].into_iter().map(|name| ComputedContinuation {
                name: name.into(),
                valid_rows: 1,
                since: 0,
                first_present: None,
                state: None,
                state_before_last: None,
                checkpoint: Some(Checkpoint::with_raw(half - 1, half, vec![])),
                lost: None,
            }).collect(),
        };
        let err = two.with_continuation(pair, bind, admit).unwrap_err();
        assert!(matches!(&err, VolasError::Memory(msg) if msg.contains("checkpoint raw rows")), "{err}");
    }

    #[test]
    fn unheld_lead_rows_past_host_memory_are_refused() {
        let host = crate::host_memory();
        let over_f64 = usize::try_from(host / 8).unwrap() + 2;
        let bind = |_: &str| Ok((directive(), reach(2)));

        // Unheld data column exceeding host physical memory is refused before installing a lead.
        let df = continued();
        let mut unheld = df.continuation().unwrap();
        unheld.origin = over_f64;
        unheld.lead_rows = over_f64;
        unheld.lead.clear();
        unheld.computed[0].valid_rows = 0;
        unheld.computed[0].state = None;
        unheld.computed[0].state_before_last = None;
        unheld.computed[0].first_present = None;
        let err = rebuilt(&df).with_continuation(unheld, bind, admit).unwrap_err();
        assert!(matches!(&err, VolasError::Memory(why) if why.contains("physical memory")), "{err}");

        // Zero-data-column frame with over-host lead_rows is also refused.
        let mut zero_data = DataFrame::new(vec!["m".into()], vec![Column::f64(vec![1.0; 2])], None).unwrap();
        zero_data.set_computed("m", directive(), reach(2)).unwrap();
        let mut zero_cont = zero_data.continuation().unwrap();
        zero_cont.origin = over_f64;
        zero_cont.lead_rows = over_f64;
        zero_cont.computed[0].valid_rows = 0;
        zero_cont.computed[0].state = None;
        zero_cont.computed[0].state_before_last = None;
        let err = rebuilt(&zero_data).with_continuation(zero_cont, bind, admit).unwrap_err();
        assert!(matches!(&err, VolasError::Memory(why) if why.contains("physical memory")), "{err}");

        // Plain frame (no computed columns) with usize::MAX lead_rows is refused without allocating.
        let plain = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![])], None).unwrap();
        let huge_plain = Continuation {
            origin: usize::MAX,
            stale_by_write: false,
            lead_rows: usize::MAX,
            lead: vec![],
            computed: vec![],
        };
        let err = plain.with_continuation(huge_plain, bind, admit).unwrap_err();
        assert!(matches!(&err, VolasError::Memory(why) if why.contains("physical memory")), "{err}");

        // Two unheld data columns whose combined footprint exceeds host memory are refused together.
        let half_plus = usize::try_from(host / 16).unwrap() + 2;
        let two_cols = DataFrame::new(
            vec!["x".into(), "y".into(), "m".into()],
            vec![Column::f64(vec![1.0]), Column::f64(vec![2.0]), Column::f64(vec![f64::NAN])],
            None,
        )
        .unwrap();
        let mut two_cont = df.continuation().unwrap();
        two_cont.origin = half_plus;
        two_cont.lead_rows = half_plus;
        two_cont.lead.clear();
        two_cont.computed[0].valid_rows = 0;
        two_cont.computed[0].state = None;
        two_cont.computed[0].state_before_last = None;
        two_cont.computed[0].first_present = None;
        let err = two_cols.with_continuation(two_cont, bind, admit).unwrap_err();
        assert!(matches!(&err, VolasError::Memory(why) if why.contains("physical memory")), "{err}");

        // Direct unheld_lead_bytes boundary cases: zero rows, held data columns, empty zero-column frame.
        assert_eq!(Continuation::unheld_lead_bytes(0, true, [crate::DType::F64], []), 0);
        assert_eq!(Continuation::unheld_lead_bytes(10, true, [], []), 0);
        assert_eq!(Continuation::unheld_lead_bytes(10, false, [], []), 80);
        assert_eq!(Continuation::unheld_lead_bytes(10, false, [], [crate::DType::F64, crate::DType::I64]), 168);
    }
}
