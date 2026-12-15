//! Shared `LiveFrame` and checkpoint fixtures for history checkpoint tests.

use std::sync::Arc;

use volas_core::{Column, DType, DataFrame, Result, Scalar, Validity};
use volas_directive::live::{
    CachePublication, CacheStates, Checkpoint, CheckpointBinding, CheckpointPhase,
    ComputedContinuation, GenerationSpan, History, LiveFrame, Reach, SourceGeneration,
    SourceHistory,
};
use volas_directive::types::Ast;

pub(crate) fn directive_close() -> Ast {
    (*volas_directive::parse("close").unwrap()).clone()
}

pub(crate) fn directive_ema() -> Ast {
    (*volas_directive::parse("ema:2@close").unwrap()).clone()
}

pub(crate) fn frame(rows: usize) -> LiveFrame {
    let mut df = LiveFrame::new(
        DataFrame::new(
            vec!["close".into(), "ema".into()],
            vec![Column::f64((0..rows).map(|i| i as f64).collect()); 2],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let reach = Reach {
        lookback: 2,
        resume: 0,
        continuation: 2,
        history: History::Recursive,
    };
    checkpoint_fixtures::publish_fixture(&mut df, "ema", directive_close(), reach).unwrap();
    df
}

pub(crate) fn with_origin(df: DataFrame, origin: usize) -> LiveFrame {
    let height = df.height();
    let live = LiveFrame::new(df.clone()).unwrap();
    if origin == 0 {
        return live;
    }
    let mut snapshot = live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    snapshot.origin = origin;
    if height > 0 {
        let generation = snapshot.source_history.spans[0].generation;
        snapshot.source_history.spans = vec![GenerationSpan {
            rows: origin..origin + height,
            generation,
        }];
    } else {
        snapshot.source_history.spans.clear();
    }
    LiveFrame::new(df)
        .unwrap()
        .with_continuation(snapshot, |_| unreachable!("uncached fixture"), |_, _| false, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
        .unwrap()
}

fn anchor_binding(at: usize) -> CheckpointBinding {
    CheckpointBinding {
        key: Arc::from("ema"),
        options: Default::default(),
        source: SourceGeneration::from_words([14, 32, 1]).unwrap(),
        history_start: 0,
        covered: 0..at + 1,
        phase: CheckpointPhase::Closed,
    }
}

pub(crate) fn checkpoint(at: usize) -> Checkpoint {
    Checkpoint::with_state_in(anchor_binding(at), volas_compute::StateWords::from_vec_in(vec![at as f64], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()
}

pub(crate) fn binding(df: &LiveFrame, name: &str, since: usize, at: usize) -> CheckpointBinding {
    let key = Arc::from(df.computed_binding_key(name).unwrap());
    let options = df.computed_options(name).unwrap();
    df.checkpoint_binding(key, options, since, at + 1).unwrap()
}

pub(crate) fn state_at(df: &LiveFrame, name: &str, at: usize, words: Vec<f64>) -> Checkpoint {
    let since = df.computed_since(name).unwrap();
    Checkpoint::with_state_in(binding(df, name, since, at), volas_compute::StateWords::from_vec_in(words, &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()
}

pub(crate) fn restored_binding(
    history: &SourceHistory,
    meta: &ComputedContinuation,
    at: usize,
) -> CheckpointBinding {
    CheckpointBinding {
        key: meta.binding_key.clone(),
        options: meta.options,
        source: history.generation_at(at).unwrap(),
        history_start: meta.since,
        covered: meta.since..at + 1,
        phase: CheckpointPhase::Closed,
    }
}

pub(crate) fn valid_rows(df: &LiveFrame, name: &str) -> usize {
    df.computed_columns()
        .into_iter()
        .find(|(n, _)| n == name)
        .unwrap()
        .1
        .valid_rows
}

fn row_binding(
    df: &LiveFrame,
    name: &str,
    from: usize,
    tail: &Column,
    continues: bool,
) -> Option<CheckpointBinding> {
    let end = from
        .checked_add(tail.len())
        .filter(|end| *end <= df.height())?;
    if tail.is_empty() {
        return None;
    }
    let key = Arc::from(df.computed_binding_key(name)?);
    let options = df.computed_options(name)?;
    let since = if !continues && from == 0 {
        df.origin()
    } else {
        df.computed_since(name)?
    };
    df.checkpoint_binding(key, options, since, df.origin() + end)
        .ok()
}

pub(crate) fn update_computed_tail(
    df: &mut LiveFrame,
    name: &str,
    from: usize,
    tail: &Column,
) -> Result<()> {
    let source_binding = row_binding(df, name, from, tail, false);
    df.publish_computed_in(
        name,
        CachePublication::Rows {
            from,
            tail,
            continues: false,
            states: CacheStates::Unchanged,
            anchors: Vec::new(),
            pending: None,
            source_binding,
        },
     &mut volas_core::MemoryBudget::host_default())
}

pub(crate) fn update_computed_value(
    df: &mut LiveFrame,
    name: &str,
    row: usize,
    value: f64,
) -> Result<()> {
    let tail = match df.frame().column(name)?.dtype() {
        DType::Bool => Column::bool_with(
            vec![value != 0.0],
            Validity::from_valid_iter(1, [!value.is_nan()])?,
        )?,
        _ => Column::f64(vec![value]),
    };
    update_computed_tail(df, name, row, &tail)
}

pub(crate) fn continue_computed(
    df: &mut LiveFrame,
    name: &str,
    from: usize,
    tail: &Column,
    state: Option<Vec<f64>>,
    before: Option<Vec<f64>>,
) -> Result<()> {
    let source_binding = row_binding(df, name, from, tail, true);
    df.publish_computed_in(
        name,
        CachePublication::Rows {
            from,
            tail,
            continues: true,
            states: CacheStates::Words([state, before]),
            anchors: Vec::new(),
            pending: None,
            source_binding,
        },
     &mut volas_core::MemoryBudget::host_default())
}

pub(crate) fn set_computed_states(
    df: &mut LiveFrame,
    name: &str,
    state: Option<Vec<f64>>,
    before: Option<Vec<f64>>,
) -> Result<()> {
    let end = valid_rows(df, name);
    let from = end.saturating_sub(1);
    let tail = df.frame().column(name)?.slice(from, end)?;
    let source_binding = row_binding(df, name, from, &tail, false);
    df.publish_computed_in(
        name,
        CachePublication::Rows {
            from,
            tail: &tail,
            continues: false,
            states: CacheStates::Words([state, before]),
            anchors: Vec::new(),
            pending: None,
            source_binding,
        },
     &mut volas_core::MemoryBudget::host_default())
}

pub(crate) fn resume_computed_value(
    df: &mut LiveFrame,
    name: &str,
    step: impl FnOnce(&LiveFrame, &[f64], usize, &mut [f64]) -> Result<Option<Scalar>>,
) -> Result<Option<Scalar>> {
    df.advance_computed_in(name, &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        session.step_words(frame, step).map(drop)
    })
}

pub(crate) fn nullable_f64(values: impl IntoIterator<Item = Option<f64>>) -> Column {
    let items: Vec<Option<f64>> = values.into_iter().collect();
    let data: Vec<f64> = items.iter().map(|v| v.unwrap_or(0.0)).collect();
    let valid = Validity::from_valid_iter(items.len(), items.iter().map(Option::is_some)).unwrap();
    Column::f64_with(data, valid).unwrap()
}

pub(crate) fn anchor_frame(rows: usize) -> LiveFrame {
    let mut df = LiveFrame::new(
        DataFrame::new(vec!["ema".into()], vec![Column::f64(vec![0.0; rows])], None).unwrap(),
    )
    .unwrap();
    checkpoint_fixtures::publish_fixture(&mut df,
        "ema",
        (*volas_directive::parse("ema").unwrap()).clone(),
        Reach {
            lookback: 0,
            resume: 0,
            continuation: 0,
            history: History::Recursive,
        })
    .unwrap();
    df
}

#[path = "../support/checkpoints.rs"]
pub(super) mod checkpoint_fixtures;
