//! A [`LiveFrame`]'s continuation as plain data for cross-process serialization.

use std::collections::HashSet;
use std::sync::Arc;

use volas_core::materialization::StateWorkspace;
use volas_core::{Column, DType, MemoryBudget, Result, SeededHashMap, VolasError};
use volas_compute::IndicatorOptions;

use crate::types::Ast;

use super::lead::{HistoryCompat, Lead};
use super::window::WindowState;
use super::{
    Anchors, Checkpoint, CheckpointBinding, CheckpointPhase, CheckpointRef, ComputedMeta,
    LiveFrame, Reach, SourceHistory, StaleCause, StateBuffer,
};

#[derive(Clone, Copy, Debug)]
pub enum Carried<'a> {
    State {
        binding: &'a CheckpointBinding,
        words: &'a [f64],
    },
    Checkpoint(&'a Checkpoint),
}

#[derive(Clone, Debug, PartialEq)]
pub struct BoundStateWords {
    pub binding: CheckpointBinding,
    pub words: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ComputedContinuation {
    pub name: String,
    pub options: IndicatorOptions,
    pub binding_key: Arc<str>,
    pub valid_rows: usize,
    pub since: usize,
    pub first_present: Option<usize>,
    pub state: Option<BoundStateWords>,
    pub state_before_last: Option<BoundStateWords>,
    pub checkpoint: Option<Checkpoint>,
    pub lost: Option<VolasError>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LiveContinuation {
    pub origin: usize,
    pub stale_by_write: bool,
    pub lead_rows: usize,
    pub lead: Vec<(String, Column)>,
    pub computed: Vec<ComputedContinuation>,
    pub source_history: SourceHistory,
}

impl LiveContinuation {
    pub fn unheld_lead_bytes(
        lead_rows: usize,
        has_data_columns: bool,
        unheld_data_dtypes: impl IntoIterator<Item = DType>,
        computed_dtypes: impl IntoIterator<Item = DType>,
    ) -> u128 {
        if lead_rows == 0 {
            return 0;
        }
        if has_data_columns {
            unheld_data_dtypes.into_iter().fold(0u128, |sum, dt| {
                sum.saturating_add(volas_core::na_storage_bytes(dt, lead_rows))
            })
        } else {
            let mut count = 0usize;
            let sum = computed_dtypes.into_iter().fold(0u128, |sum, dt| {
                count += 1;
                sum.saturating_add(volas_core::na_storage_bytes(dt, lead_rows))
            });
            if count > 0 {
                sum
            } else {
                volas_core::na_storage_bytes(DType::F64, lead_rows)
            }
        }
    }

    pub fn refuse(why: impl std::fmt::Display) -> VolasError {
        VolasError::Value(format!("the frame's continuation is not its own: {why}"))
    }

    pub fn admit_origin_range(origin: usize, height: usize, carried: bool) -> Result<usize> {
        WindowState::admit_origin(origin, height, carried)
            .map_err(|_| Self::refuse(format!("{height} rows at position {origin}")))
    }

    pub fn admit_retained_start(origin: usize, lead_rows: usize) -> Result<usize> {
        origin.checked_sub(lead_rows).ok_or_else(|| {
            Self::refuse(format!(
                "{lead_rows} rows before row 0, at position {origin}; the lead starts before the source history"
            ))
        })
    }

    pub fn refuse_lead_error(name: &str, error: &VolasError) -> VolasError {
        let detail = error.detail();
        Self::refuse(format!("\"lead\" rows of \"{name}\": {detail}"))
    }
}

impl LiveFrame {
    #[doc(hidden)]
    pub fn continuation(&self) -> Result<LiveContinuation> {
        let names = self.frame.names();
        let height = self.frame.height();
        let (lead_rows, lead) = match &self.lead {
            Some(lead) if lead.len() > 0 => {
                lead.admit_export(names)?;
                let mut out = Vec::new();
                for name in names.iter() {
                    if let Some(col) = lead.rows_of(name)? {
                        out.push((name.clone(), col));
                    }
                }
                (lead.len(), out)
            }
            _ => (0, Vec::new()),
        };
        let states = self
            .computed
            .values()
            .flat_map(|meta| meta.state.iter().chain(&meta.state_before_last));
        let checkpoint_bytes = self
            .computed
            .values()
            .filter_map(|meta| meta.checkpoint.as_ref())
            .map(|point| point.raw_copy_bytes())
            .sum::<u128>();
        let snapshot_bytes = states
            .clone()
            .map(StateBuffer::snapshot_bytes)
            .sum::<u128>()
            + checkpoint_bytes;
        let resident = self
            .computed
            .values()
            .map(ComputedMeta::state_bytes)
            .sum::<u128>();
        let mut budget = MemoryBudget::host_default();
        let mut workspace =
            StateWorkspace::admit("continuation snapshots", resident, snapshot_bytes, &mut budget)?;
        let computed: Vec<ComputedContinuation> = names
            .iter()
            .filter_map(|name| Some((name, self.computed.get(name.as_str())?)))
            .map(|(name, meta)| -> Result<_> {
                Ok(ComputedContinuation {
                    name: name.clone(),
                    options: meta.options,
                    binding_key: meta.binding_key.clone(),
                    valid_rows: meta.valid_rows,
                    since: meta.since,
                    first_present: meta.first_present_row(),
                    state: self.snapshot_endpoint(
                        name,
                        false,
                        meta.state.as_ref(),
                        &mut workspace,
                    )?,
                    state_before_last: self.snapshot_endpoint(
                        name,
                        true,
                        meta.state_before_last.as_ref(),
                        &mut workspace,
                    )?,
                    checkpoint: self
                        .computed_checkpoint_ref(name)
                        .map(|point| {
                            let mut snapshot = point.copy_in(&mut workspace)?;
                            if snapshot.binding().covered.end < self.origin + height {
                                snapshot.set_phase_in(CheckpointPhase::Closed, &mut budget)?;
                            }
                            Ok::<_, VolasError>(snapshot)
                        })
                        .transpose()?,
                    lost: meta.lost.clone(),
                })
            })
            .collect::<Result<_>>()?;
        let retained = self.origin - lead_rows..self.origin + height;
        let hidden = computed
            .iter()
            .filter_map(|entry| entry.checkpoint.as_ref())
            .map(Checkpoint::source_rows);
        let source_history = self
            .source
            .select(retained.clone(), hidden, &mut budget)?
            .snapshot()?;
        source_history.validate(retained)?;
        Ok(LiveContinuation {
            origin: self.origin,
            stale_by_write: self.stale_by == StaleCause::Write,
            lead_rows,
            lead,
            computed,
            source_history,
        })
    }

    fn snapshot_endpoint(
        &self,
        name: &str,
        previous: bool,
        state: Option<&StateBuffer>,
        workspace: &mut StateWorkspace,
    ) -> Result<Option<BoundStateWords>> {
        let Some(state) = state else {
            return Ok(None);
        };
        let mut binding = self
            .computed_state_binding(name, previous)
            .cloned()
            .ok_or_else(|| {
                VolasError::Value(format!("computed state of \"{name}\" has no source proof"))
            })?;
        if binding.covered.end < self.origin + self.frame.height() {
            binding.phase = CheckpointPhase::Closed;
        }
        let words = state.snapshot_vec(workspace)?.into_owned();
        Ok(Some(BoundStateWords { binding, words }))
    }

    #[doc(hidden)]
    pub fn with_continuation(
        mut self,
        continuation: LiveContinuation,
        bind: impl Fn(&str) -> Result<(Ast, Reach)>,
        admits: impl Fn(&Ast, Carried<'_>) -> bool,
        reservation: volas_core::materialization::MemoryReservation,
        budget: &mut MemoryBudget,
    ) -> Result<LiveFrame> {
        let LiveContinuation {
            origin,
            stale_by_write,
            lead_rows,
            lead,
            computed,
            source_history,
        } = continuation;
        if !self.computed.is_empty() || self.origin != 0 || self.lead.is_some() {
            return Err(LiveContinuation::refuse(
                "the frame already continues a series",
            ));
        }
        let retained_start = LiveContinuation::admit_retained_start(origin, lead_rows)?;
        if lead_rows == 0 && !lead.is_empty() {
            return Err(LiveContinuation::refuse(format!(
                "rows of \"{}\" before row 0",
                lead[0].0
            )));
        }
        let height = self.frame.height();
        let held_end = LiveContinuation::admit_origin_range(origin, height, !computed.is_empty())?;
        source_history
            .validate(retained_start..held_end)
            .map_err(|error| LiveContinuation::refuse(error.detail()))?;
        let preadmitted = reservation.is_tracked_by(budget);
        self.adopt_reservation(Some(reservation), budget)?;
        let names = self.frame.names();
        let cols = self.frame.columns();
        let data: HashSet<String> = {
            let computed_names: HashSet<&str> = computed.iter().map(|c| c.name.as_str()).collect();
            names
                .iter()
                .filter(|n| !computed_names.contains(n.as_str()))
                .cloned()
                .collect()
        };
        let mut held: Vec<Option<Column>> = vec![None; names.len()];
        for (name, column) in lead {
            let position = self.frame.column_pos(&name).filter(|&at| {
                column.len() == lead_rows && data.contains(&name) && held[at].is_none()
            });
            let Some(position) = position else {
                return Err(LiveContinuation::refuse(format!(
                    "rows of \"{name}\" before row 0"
                )));
            };
            held[position] = Some(column);
        }
        if lead_rows > 0 {
            let unheld = LiveContinuation::unheld_lead_bytes(
                lead_rows,
                !data.is_empty(),
                names
                    .iter()
                    .enumerate()
                    .filter(|&(i, name)| held[i].is_none() && data.contains(name))
                    .map(|(i, _)| cols[i].dtype()),
                names
                    .iter()
                    .enumerate()
                    .filter(|&(_, name)| !data.contains(name))
                    .map(|(i, _)| cols[i].dtype()),
            );
            budget.check_transient(lead_rows, unheld, "lead rows")?;
            volas_core::admit_rows(lead_rows)?;
        }
        let mut bound = Vec::with_capacity(computed.len());
        {
            let mut history: Vec<HistoryCompat<'_>> = cols.iter().map(HistoryCompat::of).collect();
            if lead_rows > 0 {
                for (pos, lead_col) in held.iter().enumerate() {
                    if let Some(column) = lead_col {
                        let name = &names[pos];
                        history[pos]
                            .admit(column)
                            .map_err(|e| LiveContinuation::refuse_lead_error(name, &e))?;
                    }
                }
            }
            let mut seen_computed: HashSet<&str> = HashSet::with_capacity(computed.len());
            let mut unbacked_raw_bytes = 0u128;
            for column in &computed {
                let name = column.name.as_str();
                if column.valid_rows > height
                    || column.since > origin
                    || !self.frame.has_column(name)
                    || !seen_computed.insert(name)
                {
                    return Err(LiveContinuation::refuse(format!(
                        "the cached column \"{name}\""
                    )));
                }
                let end = origin + column.valid_rows;
                let bound_to_column = |binding: &CheckpointBinding| {
                    binding.same_history(&column.binding_key, column.options, column.since)
                        && source_history.proves(binding)
                        && binding.fits_frame(origin, height)
                };
                let described = column.state.as_ref().is_none_or(|record| {
                    column.valid_rows > 0
                        && record.binding.covered.end == end
                        && bound_to_column(&record.binding)
                });
                let earlier = column.state_before_last.as_ref().is_none_or(|record| {
                    column.state.is_some()
                        && column.valid_rows > 1
                        && record.binding.covered.end == end - 1
                        && bound_to_column(&record.binding)
                });
                if !(described && earlier) {
                    return Err(LiveContinuation::refuse(format!(
                        "the carried state of \"{name}\""
                    )));
                }
                let (directive, reach) = bind(name)?;
                let field = |field: &str| {
                    LiveContinuation::refuse(format!("\"{field}\" of the cached column \"{name}\""))
                };
                if column.first_present.is_some_and(|at| at < column.since || at >= held_end) {
                    return Err(field("first_present"));
                }
                if column.state.as_ref().is_some_and(|record| {
                    !admits(
                        &directive,
                        Carried::State {
                            binding: &record.binding,
                            words: &record.words,
                        },
                    )
                }) {
                    return Err(field("state"));
                }
                if column.state_before_last.as_ref().is_some_and(|record| {
                    !admits(
                        &directive,
                        Carried::State {
                            binding: &record.binding,
                            words: &record.words,
                        },
                    )
                }) {
                    return Err(field("state_before_last"));
                }
                if column.checkpoint.is_some() && column.lost.is_some() {
                    return Err(field("lost"));
                }
                if let Some(point) = &column.checkpoint {
                    let binding = point.binding();
                    let same_key = binding.key == column.binding_key
                        || (stale_by_write && crate::exec_resume::history::same_binding_lineage(
                            &column.binding_key, &binding.key,
                        ));
                    let matches_checkpoint = same_key
                        && binding.options == column.options
                        && crate::exec_resume::history::checkpoint_history_start_matches(&directive, point, column.since)
                        && source_history.proves(binding)
                        && binding.fits_frame(origin, height);
                    if point.at.checked_add(1) != Some(binding.covered.end) || !matches_checkpoint {
                        return Err(field("checkpoint.at"));
                    }
                    if !point.valid_record() {
                        return Err(field("checkpoint.raw"));
                    }
                    if point.state.is_none()
                        && !point.raw.iter().all(|(col_name, col)| {
                                data.contains(col_name)
                                    && self
                                        .frame
                                        .column_pos(col_name)
                                        .is_some_and(|pos| history[pos].admit(col).is_ok())
                            })
                    {
                        return Err(field("checkpoint.raw"));
                    }
                    if !admits(&directive, Carried::Checkpoint(point)) {
                        return Err(field(if point.state.is_some() {
                            "checkpoint.state"
                        } else {
                            "checkpoint.raw"
                        }));
                    }
                    if point.state.is_none() && point.raw.is_empty() {
                        unbacked_raw_bytes = unbacked_raw_bytes
                            .saturating_add(Checkpoint::unbacked_raw_bytes(point.raw_rows));
                        budget.check_transient(
                            point.raw_rows,
                            unbacked_raw_bytes,
                            "checkpoint raw rows",
                        )?;
                    }
                }
                bound.push((directive, reach));
            }
        }
        if !computed.is_empty() {
            self.frame.bump_schema_identity();
        }
        let mut restored =
            SeededHashMap::with_capacity_and_hasher(computed.len(), Default::default());
        for (column, (directive, reach)) in computed.into_iter().zip(bound) {
            let ComputedContinuation {
                name,
                options,
                binding_key,
                valid_rows,
                since,
                first_present,
                state,
                state_before_last,
                checkpoint,
                lost,
            } = column;
            let mut state_bindings = [None, None];
            let mut records = [state, state_before_last].into_iter();
            let [state, before] = std::array::from_fn(|index| {
                records.next().flatten().map(|record| {
                    state_bindings[index] = Some(record.binding);
                    record.words
                })
            });
            let mut workspace = budget.workspace("restore endpoint state").sub_budget(1, 0)?;
            let [state, state_before_last] = if preadmitted {
                let bytes = StateBuffer::word_pair_bytes([state.as_ref(), before.as_ref()]);
                let reserved = self.reservation.bytes();
                let stage = self.reservation.stage_growth(budget, height, reserved, "restored frame")?;
                let mut prepaid = stage.mutation_budget(budget, reserved.saturating_sub(bytes));
                StateBuffer::word_pair_in_budget([state, before], 0, &mut prepaid)?
            } else {
                StateBuffer::word_pair_in_budget([state, before], 0, &mut workspace)?
            };
            let state_bindings =
                super::state_binding::own_state_proofs_in(state_bindings, &workspace)?;
            let endpoints = if preadmitted { 0 } else {
                StateBuffer::resident_bytes([state.as_ref(), state_before_last.as_ref()])
            };
            let proofs = if state_bindings.is_some() { super::state_binding::STATE_PROOF_BYTES } else { 0 };
            let bytes = self.reservation.bytes().saturating_add(endpoints).saturating_add(proofs);
            self.reservation.try_resize(budget, height, bytes, "restore endpoint state")?;
            let checkpoint_lead_rows = checkpoint
                .as_ref()
                .map(|point| point.lead_rows_required(&directive))
                .transpose()?
                .unwrap_or(0);
            let checkpoint = checkpoint
                .map(|mut point| {
                    let mut workspace = budget.workspace("restore checkpoint").sub_budget(1, 0)?;
                    if point.binding().covered.end < held_end {
                        point.set_phase_in(CheckpointPhase::Closed, &mut workspace)?;
                    }
                    let payload = point.allocated_bytes();
                    let credit = point.state.as_ref().map_or(0, |words| words.charged_state_bytes(budget));
                    let (point, added) = if preadmitted {
                        (CheckpointRef::admit_staged(point, &mut workspace)?, 0)
                    } else {
                        (CheckpointRef::admit_owned(point, 0, &mut workspace)?, payload.saturating_sub(credit))
                    };
                    let bytes = self.reservation.bytes().saturating_add(added)
                        .saturating_add(CheckpointRef::HEADER_BYTES as u128);
                    self.reservation.try_resize(budget, height, bytes, "restore checkpoint")?;
                    Ok::<_, VolasError>(point)
                })
                .transpose()?;
            restored.insert(
                Arc::from(name.as_str()),
                ComputedMeta {
                    directive: Arc::new(directive),
                    reach,
                    options,
                    binding_key,
                    state_bindings,
                    valid_rows,
                    state,
                    state_before_last,
                    since,
                    checkpoint,
                    checkpoint_lead_rows,
                    pending: None,
                    anchors: Anchors::default(),
                    forked_anchors: false,
                    lost,
                    first_present: first_present.and_then(|row| std::num::NonZeroUsize::new(row + 1)),
                },
            );
        }
        self.replace_computed(restored);
        self.origin = origin;
        self.source = super::generation::SourceDirectory::restored(source_history);
        self.stale_by = if stale_by_write {
            StaleCause::Write
        } else {
            StaleCause::Append
        };
        self.refresh_first_computed();
        if lead_rows > 0 {
            self.lead = Some(Lead::holding(self.frame.name_to_idx_arc(), held, lead_rows));
        }
        self.sync_reservation(budget)?;
        Ok(self)
    }
}
