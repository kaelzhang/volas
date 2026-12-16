//! Source-backed fixtures for tests that deliberately construct a checkpoint.

#![allow(dead_code)]
use volas_compute::StateWords;
use volas_core::{Column, DataFrame};
use volas_directive::{
    exec::checkpoint_key,
    live::{
        CachePublication, CacheStates, Checkpoint, CheckpointBinding, CheckpointPhase, CheckpointRef, GenerationSpan,
        LiveFrame, SourceGeneration,
    },
    types::Ast,
};

pub fn with_origin(frame: DataFrame, origin: usize) -> LiveFrame {
    let height = frame.height();
    let live = LiveFrame::new(frame.clone()).unwrap();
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
    LiveFrame::new(frame)
        .unwrap()
        .with_continuation(snapshot, |_| unreachable!("uncached source fixture"), |_, _| false, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
        .unwrap()
}

fn live_key(frame: &LiveFrame, node: &Ast) -> volas_core::Result<std::sync::Arc<str>> {
    let node = volas_directive::bind_live_frame(frame, node)?;
    checkpoint_key(&node, |name| frame.frame().column(name).ok().map(Column::dtype))
}

pub fn binding(frame: &LiveFrame, node: &Ast, since: usize, end: usize) -> CheckpointBinding {
    let key = live_key(frame, node).unwrap();
    frame.checkpoint_binding(key, Default::default(), since, end).unwrap()
}

/// Use the source directory from the published snapshot to keep proof of the cut rows.
pub fn retained(frame: &LiveFrame, cut: usize) -> LiveFrame {
    let rows = frame.frame().slice_data(cut, frame.height()).unwrap();
    let mut snapshot = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    snapshot.origin = frame.origin() + cut;
    LiveFrame::new(
        DataFrame::new(rows.names().to_vec(), rows.columns().to_vec(), Some((**rows.index()).clone()))
            .unwrap(),
    )
    .unwrap()
    .with_continuation(snapshot, |_| unreachable!("uncached source fixture"), |_, _| false, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
    .unwrap()
}

pub fn standalone_binding(frame: &DataFrame, node: &Ast, since: usize, end: usize) -> CheckpointBinding {
    let key = checkpoint_key(node, |name| frame.column(name).ok().map(Column::dtype)).unwrap();
    CheckpointBinding {
        key,
        options: Default::default(),
        source: SourceGeneration::from_words([0, 0, 1]).unwrap(),
        history_start: since,
        covered: since..end,
        phase: if frame.height() > 0 && end == frame.height() {
            CheckpointPhase::Forming
        } else {
            CheckpointPhase::Closed
        },
    }
}

pub fn standalone_state(
    frame: &DataFrame, node: &Ast, since: usize, end: usize, words: &[f64],
) -> Checkpoint {
    Checkpoint::with_state_in(standalone_binding(frame, node, since, end), volas_compute::StateWords::from_vec_in(words.to_vec(), &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()
}

pub fn rebind(frame: &LiveFrame, node: &Ast, point: Checkpoint) -> Checkpoint {
    let b = point.binding();
    let key = live_key(frame, node).unwrap();
    let bound = frame.checkpoint_binding(key, b.options, b.history_start, b.covered.end).unwrap();
    if let Some(positions) = point.observation_positions() {
        use volas_directive::live::ObservationGeneration;
        let mut generations = Vec::<ObservationGeneration>::new();
        let coordinates = Checkpoint::observation_coordinates(positions, point.stage_history().iter().map(|stage| stage.positions()));
        for (slot, row) in coordinates.enumerate() {
            let token = frame.source_generation_at(row).unwrap();
            if let Some(run) = generations.last_mut().filter(|run| run.token == token) {
                run.end = slot + 1;
            } else {
                generations.push(ObservationGeneration { end: slot + 1, token });
            }
        }
        return Checkpoint::with_window_history_in(
            bound, point.raw.to_vec(), positions.to_vec(), point.stage_history().to_vec(),
            generations, &mut volas_core::MemoryBudget::host_default(),
        ).unwrap();
    }
    match point.state {
        Some(words) => Checkpoint::with_state_in(bound, words, &mut volas_core::MemoryBudget::host_default()).unwrap(),
        None => Checkpoint::with_raw_in(bound, point.raw.into_vec(), &mut volas_core::MemoryBudget::host_default()).unwrap(),
    }
}

pub fn raw_state(
    frame: &LiveFrame, node: &Ast, since: usize, end: usize, words: &[f64],
) -> Checkpoint {
    Checkpoint::with_state_in(binding(frame, node, since, end), volas_compute::StateWords::from_vec_in(words.to_vec(), &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap()
}

pub fn install_words(
    frame: &mut LiveFrame,
    name: &str,
    node: &Ast,
    values: Column,
    endpoints: [Option<StateWords>; 2],
    anchors: Vec<Checkpoint>,
) {
    let proof = (!values.is_empty()).then(|| binding(frame, node, frame.origin(), frame.origin() + frame.height()));
    let binding_key = live_key(frame, node).unwrap();
    let anchors = anchors.into_iter().map(|cp| {
        if cp.binding().key == binding_key && frame.proves_checkpoint(cp.binding()) { cp } else { rebind(frame, node, cp) }
    }).collect();
    frame.publish_computed_in(name, CachePublication::Install {
        values,
        directive: node.clone(),
        reach: volas_directive::lookback::reach(node),
        states: endpoints.map(|words| words.map(|words| volas_directive::live::StateBuffer::try_from_in(&words, &mut volas_core::MemoryBudget::host_default()).unwrap())),
        anchors,
        options: Default::default(),
        binding_key,
        source_binding: proof,
    }, &mut volas_core::MemoryBudget::host_default()).unwrap();
}


/// Mark values supplied by a fixture through the column-role transaction.
pub fn publish_fixture(
    live: &mut LiveFrame,
    name: &str,
    directive: Ast,
    reach: volas_directive::live::Reach,
) -> volas_core::Result<()> {
    let Some(pos) = live.frame().column_pos(name) else { return Ok(()); };
    let key = std::sync::Arc::from(name);
    live.replace_column_role(
        pos, name, None,
        Some((directive, reach, key, Default::default())),
        0, &mut volas_core::MemoryBudget::host_default(),
    )
}

/// Replace the first input cell so invalidation follows the actual write path.
pub fn write_changed_input(live: &mut LiveFrame, name: &str) -> volas_core::Result<()> {
    let mut budget = volas_core::MemoryBudget::host_default();
    let source = live.frame().column(name)?;
    if live.is_computed(name) {
        return live.assign_column_with_tf(name, source.clone(), None, &mut budget);
    }
    let value = match source.dtype() {
        volas_core::DType::F64 => Column::f64(vec![if source.get_f64(0) == 0.0 { 1.0 } else { 0.0 }]),
        volas_core::DType::F32 => Column::f32(vec![if source.get_f64(0) == 0.0 { 1.0 } else { 0.0 }]),
        volas_core::DType::I64 => Column::i64(vec![if source.get_f64(0) == 0.0 { 1 } else { 0 }]),
        volas_core::DType::I32 => Column::i32(vec![if source.get_f64(0) == 0.0 { 1 } else { 0 }]),
        _ => return Err(volas_core::VolasError::DType("fixture needs numeric input".into())),
    };
    let col = live.frame().column_pos(name).expect("fixture input");
    live.apply_cell_writes(vec![volas_core::CellWrite { col, rows: vec![0], values: value }], &mut budget)
}

/// Revisit the cached suffix through a source edit with identical values.
pub fn revisit_close_from(frame: &mut LiveFrame, from: usize, budget: &mut volas_core::MemoryBudget) {
    let values = frame.frame().column("close").unwrap().clone();
    let value = values.get_f64(from);
    let replacement = if value == 0.0 { 1.0 } else { 0.0 };
    let changed = match values.dtype() {
        volas_core::DType::F64 => Column::f64(vec![replacement]),
        volas_core::DType::F32 => Column::f32(vec![replacement as f32]),
        volas_core::DType::I64 => Column::i64(vec![replacement as i64]),
        volas_core::DType::I32 => Column::i32(vec![replacement as i32]),
        dtype => panic!("unexpected fixture dtype {dtype}"),
    };
    let col = frame.frame().column_pos("close").unwrap();
    frame.apply_cell_writes(vec![volas_core::CellWrite { col, rows: vec![from], values: changed }], budget).unwrap();
    frame.apply_cell_writes(vec![volas_core::CellWrite {
        col, rows: vec![from], values: values.slice(from, from + 1).unwrap(),
    }], budget).unwrap();
}

/// Attach a deliberately constructed pending point through cache publication.
pub fn publish_pending(
    frame: &mut LiveFrame,
    name: &str,
    point: Checkpoint,
    budget: &mut volas_core::MemoryBudget,
) -> volas_core::Result<CheckpointRef> {
    let since = frame.computed_since(name).unwrap();
    let options = frame.computed_options(name).unwrap();
    let key = frame.computed_binding_key(name).unwrap().into();
    let end = point.binding().covered.end.saturating_sub(frame.origin()).max(1);
    let tail = frame.frame().column(name)?.slice(0, end)?;
    let proof = frame.checkpoint_binding(key, options, since, frame.origin() + end)?;
    let point = CheckpointRef::admit_owned(point, 0, budget)?;
    frame.publish_computed_in(name, CachePublication::Rows {
        from: 0,
        tail: &tail,
        continues: false,
        states: CacheStates::Unchanged,
        anchors: Vec::new(),
        pending: Some(Some(point.clone())),
        source_binding: Some(proof),
    }, budget)?;
    Ok(point)
}

/// Read the first present row from the published continuation.
pub fn published_first_present(frame: &LiveFrame, name: &str) -> Option<usize> {
    let mut budget = volas_core::MemoryBudget::host_default();
    let image = budget.transient(|scope| frame.continuation(scope)).unwrap();
    image.computed.into_iter().find(|entry| entry.name == name)?.first_present
}

/// Publish an anchor fixture through the same closed-row gate as cache refresh.
pub trait PublishAnchorFixture {
    fn publish_fixture_anchors(
        &mut self, name: &str, anchors: Vec<Checkpoint>, budget: &mut volas_core::MemoryBudget,
    ) -> volas_core::Result<()>;
}

impl PublishAnchorFixture for LiveFrame {
    fn publish_fixture_anchors(
        &mut self, name: &str, anchors: Vec<Checkpoint>, budget: &mut volas_core::MemoryBudget,
    ) -> volas_core::Result<()> {
        if anchors.is_empty() {
            return Ok(());
        }
        let height = self.height();
        let from = height.checked_sub(1).expect("anchors need live rows");
        let tail = self.frame().column(name)?.slice(from, height)?;
        let proof = self.checkpoint_binding(
            self.computed_binding_key(name).unwrap().into(),
            self.computed_options(name).unwrap(), self.computed_since(name).unwrap(),
            self.origin() + height,
        )?;
        self.publish_computed_in(name, CachePublication::Rows {
            from, tail: &tail, continues: true, states: CacheStates::Unchanged,
            anchors, pending: None, source_binding: Some(proof),
        }, budget)
    }
}
