use super::scalars;
use volas_core::dataframe::CachePublication;
use volas_core::{
    Column, DType, DataFrame, History, Index, IndexKind, IndicatorOptions, MemoryBudget, NanPolicy,
    Reach, ReductionOptions, Scalar, VolasError,
};

fn range_index(start: i64, len: usize) -> Index {
    Index::new(None, IndexKind::Range { start, len }).unwrap()
}

struct NoReplay;

impl volas_core::Replay for NoReplay {
    fn boundary(&self, _: &DataFrame, _: &str, _: usize) -> volas_core::Result<Option<volas_core::Checkpoint>> {
        Ok(None)
    }

    fn continuation(&self, _: &DataFrame, _: &str, _: usize) -> volas_core::Result<Option<volas_core::CarriedStates>> {
        Ok(None)
    }
}

fn execution_workspace(bytes: u128) -> volas_core::materialization::AdmittedWorkspace {
    let mut plan = volas_core::MaterializationPlan::new("execution workspace", 0);
    let slot = plan.push_workspace(0, bytes);
    let mut admitted = plan.admit(&mut MemoryBudget::host_default()).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    workspace
}

#[test]
fn typed_cache_publication_rolls_back_wrong_dtype_and_preserves_valid_nan() {
    let source = |values| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap();
    let mut frame = source(vec![1.0]);
    let options = IndicatorOptions { nan_policy: NanPolicy::Omit, ..IndicatorOptions::default() };
    let key = std::sync::Arc::<str>::from("y");
    let source_binding = Some(frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap());
    frame.publish_computed("y", CachePublication::Install {
        values: Column::f64(vec![1.0]),
        directive: std::sync::Arc::new(()),
        reach: Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried },
        states: [Some(vec![1.0].try_into().unwrap()), None],
        anchors: Vec::new(),
        options,
        binding_key: key,
        source_binding,
    }).unwrap();
    frame.append(&source(vec![2.0])).unwrap();
    let wrong = frame.advance_computed("y", |frame, session| {
        session.step_words(frame, |_, _, _, next| {
            next[0] = 99.0;
            Ok(Some(Scalar::Bool(true)))
        }).map(drop)
    });
    assert!(matches!(wrong, Err(VolasError::DType(_))));
    assert!(!frame.column("y").unwrap().is_valid(1));
    let value = frame.advance_computed("y", |frame, session| {
        session.step_words(frame, |_, words, _, next| {
            assert_eq!(words, [1.0]);
            next[0] = 2.0;
            Ok(Some(Scalar::F64(f64::NAN)))
        }).map(drop)
    }).unwrap();
    assert!(matches!(value, Some(Scalar::F64(x)) if x.is_nan()));
    assert!(frame.column("y").unwrap().is_valid(1));
}

#[test]
fn checkpoints_share_the_prefix_and_reject_a_different_branch_or_revised_row() {
    use std::sync::Arc;
    use volas_core::CheckpointPhase;
    let make = |start, values: Vec<f64>| {
        let index = range_index(start, values.len());
        DataFrame::new(vec!["x".into()], vec![Column::f64(values)], Some(index)).unwrap()
    };
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let mut frame = make(0, vec![1.0, 2.0]);
    let forming = frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap();
    assert_eq!(forming.phase, CheckpointPhase::Forming);
    let mut fork = frame.try_clone().unwrap();
    assert!(fork.proves_checkpoint(&forming));

    frame.append_new(&make(2, vec![3.0])).unwrap();
    fork.append_new(&make(2, vec![30.0])).unwrap();
    assert!(frame.proves_checkpoint(&forming) && fork.proves_checkpoint(&forming));
    assert_eq!(frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap().phase, CheckpointPhase::Closed);
    let last = frame.checkpoint_binding(key, options, 0, 3).unwrap();
    assert!(!fork.proves_checkpoint(&last));

    frame.replace_last_row(&make(2, vec![3.0]), 0).unwrap();
    assert!(frame.proves_checkpoint(&last));
    frame.replace_last_row(&make(2, vec![4.0]), 0).unwrap();
    assert!(!frame.proves_checkpoint(&last));
    assert!(frame.proves_checkpoint(&forming));
}

#[test]
fn publication_and_forming_rewind_keep_the_closed_proof() {
    use std::sync::Arc;
    use volas_core::{Checkpoint, CheckpointPhase};
    let make = |values| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap();
    let mut frame = make(vec![1.0, 2.0, 3.0]);
    let foreign = make(vec![1.0, 2.0, 3.0]);
    let key: Arc<str> = Arc::from("output");
    let options = IndicatorOptions::default();
    let reach = Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried };
    let install = |proof| CachePublication::Install {
        values: Column::f64(vec![1.0, 2.0, 3.0]), directive: Arc::new(()), reach,
        states: [Some(vec![3.0].try_into().unwrap()), Some(vec![2.0].try_into().unwrap())],
        anchors: Vec::new(), options, binding_key: key.clone(), source_binding: Some(proof),
    };
    let foreign_point = foreign.checkpoint_binding(key.clone(), options, 0, 3).unwrap();
    assert!(frame.publish_computed("y", install(foreign_point)).is_err());
    assert!(!frame.has_column("y"));
    let forming = frame.checkpoint_binding(key.clone(), options, 0, 3).unwrap();
    frame.publish_computed("y", install(forming.clone())).unwrap();
    assert_eq!(frame.computed_options("y"), Some(options));
    let closed = frame.computed_state_binding("y", true).cloned().unwrap();
    assert_eq!(closed.phase, CheckpointPhase::Closed);
    for (binding, bytes) in [(closed.clone(), 2.0), (forming.clone(), 3.0)] {
        let point = Checkpoint::with_state(binding, vec![bytes].try_into().unwrap()).unwrap();
        frame.set_computed_pending("y", Some(point)).unwrap();
    }
    let wrong = frame.checkpoint_binding(Arc::from("wrong"), options, 0, 2).unwrap();
    let wrong = Checkpoint::with_state(wrong, vec![2.0].try_into().unwrap()).unwrap();
    assert!(frame.set_computed_pending("y", Some(wrong)).is_err());
    assert!(frame.has_computed_pending("y", 2));

    frame.replace_last_row(&make(vec![30.0]), 0).unwrap();
    assert_eq!(frame.computed_state_binding("y", false), Some(&closed));
    assert!(frame.computed_state_binding("y", true).is_none());
    assert!(!frame.has_computed_pending("y", 2));
    assert!(!frame.proves_checkpoint(&forming));
}

#[test]
fn cell_and_column_edits_keep_only_the_unchanged_prefix() {
    use std::sync::Arc;
    use volas_core::CellWrite;
    let mut frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])], None).unwrap();
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let first = frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap();
    let last = frame.checkpoint_binding(key.clone(), options, 0, 4).unwrap();
    frame.check_writes(vec![CellWrite {
        col: 0, rows: vec![0, 0, 2], values: Column::f64(vec![99.0, 1.0, 30.0]),
    }]).unwrap().land();
    assert!(frame.proves_checkpoint(&first));
    assert!(!frame.proves_checkpoint(&last));
    let still = frame.checkpoint_binding(key, options, 0, 3).unwrap();
    frame.set_column("x", Column::f64(vec![1.0, 2.0, 30.0, 40.0])).unwrap();
    assert!(frame.proves_checkpoint(&first) && frame.proves_checkpoint(&still));
}

#[test]
fn continuation_checks_independent_source_records_and_retains_zero_column_warmup() {
    use std::sync::Arc;
    use volas_core::{Checkpoint, CheckpointPhase, SourceGeneration};
    let options = IndicatorOptions::default();
    let key: Arc<str> = Arc::from("output");
    let reach = Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried };
    let mut frame = DataFrame::from_columns(Vec::new(), Vec::new(), 4).unwrap();
    let proof = frame.checkpoint_binding(key.clone(), options, 0, 4).unwrap();
    let boundary = frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap();
    assert!(SourceGeneration::from_words([1, 2, 0]).is_err());
    assert_eq!(SourceGeneration::from_words(proof.source.words()).unwrap(), proof.source);
    let raw = Checkpoint::with_raw(boundary.clone(), Vec::new()).unwrap();
    assert_eq!(raw.raw_span(), Some((0, 2)));
    assert!(Checkpoint::with_raw(boundary, vec![("x".into(), Column::f64(vec![1.0]))]).is_err());
    frame.publish_computed("y", CachePublication::Install {
        values: Column::f64(vec![0.0; 4]), directive: Arc::new(()), reach,
        states: [Some(vec![4.0].try_into().unwrap()), Some(vec![3.0].try_into().unwrap())],
        anchors: Vec::new(), options, binding_key: key.clone(), source_binding: Some(proof.clone()),
    }).unwrap();
    frame.set_computed_checkpoint("y", Ok(raw.clone())).unwrap();
    let left = frame.rows(2, 4, &NoReplay).unwrap();
    assert_eq!(left.computed_checkpoint("y"), Some(&raw));
    assert_eq!(left.computed_state_binding("y", false), Some(&proof));
    let cropped = frame.rows(0, 3, &NoReplay).unwrap();
    assert!(cropped.computed_state_binding("y", false).is_none());
    assert!(!cropped.proves_checkpoint(&proof));
    assert_eq!(cropped.checkpoint_binding(key, options, 0, 3).unwrap().phase, CheckpointPhase::Forming);

    let rebuild = |carried| {
        DataFrame::new(left.names().to_vec(), left.columns().to_vec(), Some((**left.index()).clone())).unwrap()
            .with_continuation(carried, |_| Ok((Arc::new(()) as volas_core::Directive, reach)), |_, _| true)
    };
    let current = left.continuation().unwrap();
    assert_eq!(rebuild(current.clone()).unwrap().continuation().unwrap(), current);
    let mut bad = current.clone();
    bad.computed[0].state.as_mut().unwrap().binding.source = SourceGeneration::from_words([83, 59, 12]).unwrap();
    assert!(rebuild(bad).is_err());
    let mut bad = current;
    bad.source_history.spans.clear();
    assert!(rebuild(bad).is_err());
}

#[test]
fn staged_prefix_rephases_raw_checkpoint_without_changing_its_source() {
    use std::sync::Arc;
    use volas_core::{Checkpoint, CheckpointPhase};

    let mut frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0, 2.0])], None).unwrap();
    let key: Arc<str> = Arc::from("output");
    let options = IndicatorOptions::default();
    let reach = Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried };
    frame.set_computed_column("y", Column::f64(vec![1.0, 2.0]), Arc::new(()), reach, key.clone(), options).unwrap();
    let tail = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![3.0, 4.0, 5.0])], None).unwrap();
    frame.append(&tail).unwrap();

    let closed = frame.checkpoint_binding(key.clone(), options, 0, 3).unwrap();
    let point = Checkpoint::with_raw(closed.clone(), vec![("x".into(), Column::f64(vec![1.0, 2.0, 3.0]))]).unwrap();
    frame.set_computed_checkpoint("y", Ok(point.clone())).unwrap();
    frame.set_computed_pending("y", Some(point)).unwrap();
    let selected = frame.rows(1, 5, &NoReplay).unwrap();
    assert_eq!(selected.computed_checkpoint("y").unwrap().binding(), &closed);

    let mut staged = selected.stage_prefix("y", 2).unwrap();
    let staged_point = staged.computed_checkpoint("y").expect("staged raw checkpoint");
    let forming = staged.checkpoint_binding(key, options, 0, 3).unwrap();
    assert_eq!(forming.phase, CheckpointPhase::Forming);
    assert_eq!(forming.source, closed.source);
    assert_eq!(staged_point.binding(), &forming);
    assert_eq!(staged_point.raw_span(), Some((0, 3)));
    assert_eq!(staged_point.raw[0].1.as_f64().unwrap(), [1.0, 2.0, 3.0]);
    assert_eq!(staged.take_computed_pending("y", 2).unwrap().unwrap().binding(), &forming);
    assert!(!staged.proves_checkpoint(&closed));
    assert_eq!(selected.computed_checkpoint("y").unwrap().binding(), &closed);
}

#[test]
fn row_publication_requires_the_candidate_range_and_options_before_writing() {
    use std::sync::Arc;
    use volas_core::dataframe::CacheStates;
    let mut frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0, 2.0])], None).unwrap();
    let key: Arc<str> = Arc::from("output");
    let options = IndicatorOptions::default();
    let reach = Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried };
    frame.set_computed_column("y", Column::f64(vec![10.0, 20.0]), Arc::new(()), reach, key.clone(), options).unwrap();
    let tail = Column::f64(vec![21.0]);
    let rows = |proof| CachePublication::Rows {
        from: 1, tail: &tail, continues: false, states: CacheStates::Words([Some(vec![21.0]), None]),
        anchors: Vec::new(), pending: None, source_binding: proof,
    };
    let wrong_end = frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap();
    let wrong_options = IndicatorOptions { nan_policy: NanPolicy::Omit, ..options };
    let wrong_options = frame.checkpoint_binding(key.clone(), wrong_options, 0, 2).unwrap();
    for proof in [None, Some(wrong_end), Some(wrong_options)] {
        assert!(frame.publish_computed("y", rows(proof)).is_err());
        assert_eq!(scalars(frame.column("y").unwrap()), [Scalar::F64(10.0), Scalar::F64(20.0)]);
        assert!(frame.computed_state_binding("y", false).is_none());
    }
    let expected = frame.checkpoint_binding(key, options, 0, 2).unwrap();
    frame.publish_computed("y", rows(Some(expected.clone()))).unwrap();
    assert_eq!(frame.computed_state_binding("y", false), Some(&expected));
    assert_eq!(scalars(frame.column("y").unwrap()), [Scalar::F64(10.0), Scalar::F64(21.0)]);
}

#[test]
fn positional_append_keeps_proof_until_a_covered_cell_changes() {
    use std::sync::Arc;
    use volas_core::{CellWrite, CheckpointPhase};
    let make = |values| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap();
    let mut frame = make(vec![1.0, 2.0]);
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let first = frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap();
    let forming = frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap();
    frame.publish_computed("y", CachePublication::Install {
        values: Column::f64(vec![10.0, 20.0]),
        directive: Arc::new(()),
        reach: Reach { lookback: 0, resume: 0, continuation: 0, history: History::Carried },
        states: [Some(vec![20.0].try_into().unwrap()), None],
        anchors: Vec::new(),
        options,
        binding_key: key.clone(),
        source_binding: Some(forming.clone()),
    }).unwrap();

    frame.append(&make(vec![3.0])).unwrap();
    assert!(frame.proves_checkpoint(&forming));
    let closed = frame.computed_state_binding("y", false).unwrap();
    assert_eq!(closed.phase, CheckpointPhase::Closed);
    assert_eq!(closed.source, forming.source);
    let appended = frame.checkpoint_binding(key, options, 0, 3).unwrap();
    assert!(frame.proves_checkpoint(&appended));

    frame.check_writes(vec![CellWrite { col: 0, rows: vec![1], values: Column::f64(vec![4.0]) }])
        .unwrap().land();
    assert!(frame.proves_checkpoint(&first));
    assert!(!frame.proves_checkpoint(&forming));
    assert!(!frame.proves_checkpoint(&appended));
}

#[test]
fn same_label_append_revises_the_forming_row_before_sealing_it() {
    use std::sync::Arc;
    use volas_core::{CheckpointPhase, Index, IndexKind};
    let make = |labels: Vec<i64>, values| {
        let index = Index::new(None, IndexKind::Int64(labels.into())).unwrap();
        DataFrame::new(vec!["x".into()], vec![Column::f64(values)], Some(index)).unwrap()
    };
    let mut frame = make(vec![10, 20], vec![1.0, 0.0]);
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let first = frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap();
    let forming = frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap();

    frame.append(&make(vec![20], vec![0.0])).unwrap();
    assert!(frame.proves_checkpoint(&forming));
    frame.append(&make(vec![20, 30], vec![-0.0, 3.0])).unwrap();
    assert!(frame.proves_checkpoint(&first));
    assert!(!frame.proves_checkpoint(&forming));
    assert_eq!(frame.column("x").unwrap().as_f64().unwrap()[1].to_bits(), (-0.0f64).to_bits());
    let revised = frame.checkpoint_binding(key.clone(), options, 0, 2).unwrap();
    let appended = frame.checkpoint_binding(key, options, 0, 3).unwrap();
    assert_eq!(revised.phase, CheckpointPhase::Closed);
    assert_ne!(revised.source, appended.source);
}

#[test]
fn folded_forming_row_keeps_proof_for_identical_validity_and_value_bits() {
    use std::sync::Arc;
    use volas_core::CombineOp;
    let make = |column| DataFrame::new(vec!["x".into()], vec![column], None).unwrap();
    let nan = f64::from_bits(0x7ff8_0000_0000_0001);
    let mut frame = make(Column::f64(vec![nan]));
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let ops = [(0, 0, CombineOp::Replace)];
    let fold = |frame: &mut DataFrame, column| {
        frame.check_folded_row(&make(column), &ops).unwrap().land().unwrap();
    };
    let forming = frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap();
    fold(&mut frame, Column::f64(vec![nan]));
    assert!(frame.proves_checkpoint(&forming));
    fold(&mut frame, Column::f64(vec![f64::from_bits(nan.to_bits() + 1)]));
    assert!(!frame.proves_checkpoint(&forming));
    let valid = frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap();
    fold(&mut frame, Column::na_of(DType::F64, 1).unwrap());
    assert!(!frame.proves_checkpoint(&valid));
    let missing = frame.checkpoint_binding(key, options, 0, 1).unwrap();
    fold(&mut frame, Column::na_of(DType::F64, 1).unwrap());
    assert!(frame.proves_checkpoint(&missing));
}

#[test]
fn refused_fold_range_append_preserves_source_history_and_refunds_budget() {
    use std::sync::Arc;
    use volas_core::{CombineOp, FoldLayout};
    let make = |values| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap();
    let incoming = make(vec![3.0]);
    let mut unedited = make(vec![1.0; 64]);
    let layout = FoldLayout::new(&unedited, |_| CombineOp::Replace, ReductionOptions::default()).unwrap();
    let bars = layout.admit(&unedited, &incoming).unwrap();
    let bar = bars.bar(0).unwrap();
    let mut column_budget = MemoryBudget::host_default();
    let mut unedited_cache = None;
    bar.prepare_append_cached(&mut unedited, &mut unedited_cache).unwrap()
        .reserve(&mut column_budget).unwrap().land();
    let column_bytes = u64::try_from(column_budget.committed()).unwrap();
    assert!(column_bytes >= 64 * 8);

    let mut frame = make(vec![1.0; 64]);
    frame.replace_last_row(&make(vec![2.0]), 0).unwrap();
    let before = frame.continuation().unwrap().source_history;
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let forming = frame.checkpoint_binding(key.clone(), options, 0, 64).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(column_bytes));
    let mut cache = None;
    assert!(matches!(
        bar.prepare_append_cached(&mut frame, &mut cache).unwrap().reserve(&mut budget),
        Err(VolasError::Memory(message)) if message.contains("source history")
    ));
    assert_eq!(budget.committed(), 0);
    assert!(cache.is_none());
    assert_eq!(frame.continuation().unwrap().source_history, before);
    assert_eq!(frame.column("x").unwrap().as_f64().unwrap()[63], 2.0);
    assert_eq!(frame.index().len(), 64);
    assert!(frame.proves_checkpoint(&forming));

    let mut budget = MemoryBudget::host_default();
    bar.prepare_append_cached(&mut frame, &mut cache).unwrap().reserve(&mut budget).unwrap().land();
    assert!(frame.proves_checkpoint(&forming));
    assert!(frame.checkpoint_binding(key, options, 0, 65).is_ok());
}

#[test]
fn append_new_prices_a_fork_even_without_column_or_index_growth() {
    use std::sync::Arc;
    let make = |start| DataFrame::new(Vec::new(), Vec::new(), Some(range_index(start, 1))).unwrap();
    let mut frame = make(0).try_clone().unwrap();
    let incoming = make(1);
    let before = frame.continuation().unwrap().source_history;
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let forming = frame.checkpoint_binding(key.clone(), options, 0, 1).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(0));

    assert!(matches!(frame.append_new_with_budget(&incoming, Some(&mut budget)), Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);
    assert_eq!(frame.continuation().unwrap().source_history, before);
    assert_eq!(frame.index().len(), 1);
    assert!(frame.proves_checkpoint(&forming));

    frame.append_new_with_budget(&incoming, Some(&mut MemoryBudget::host_default())).unwrap();
    assert!(frame.proves_checkpoint(&forming));
    let appended = frame.checkpoint_binding(key, options, 0, 2).unwrap();
    assert_ne!(appended.source, forming.source);
}

#[test]
fn dropping_a_reserved_raw_append_leaves_the_directory_unpublished() {
    use volas_core::{CombineOp, FoldLayout};
    let make = || DataFrame::from_columns(Vec::new(), Vec::new(), 1).unwrap();
    let mut raw = make().try_clone().unwrap();
    let incoming = make();
    let layout = FoldLayout::new(&raw, |_| CombineOp::Replace, ReductionOptions::default()).unwrap();
    let bars = layout.admit(&raw, &incoming).unwrap();
    let bar = bars.bar(0).unwrap();
    let before = raw.continuation().unwrap().source_history;
    let mut cached = None;
    let mut budget = MemoryBudget::host_default();

    let reserved = bar.prepare_append_cached(&mut raw, &mut cached).unwrap().reserve(&mut budget).unwrap();
    assert!(budget.committed() > 0);
    drop(reserved);
    assert!(cached.is_none());
    assert_eq!(raw.height(), 1);
    assert_eq!(raw.source_directory_bytes(), 0);
    assert_eq!(raw.continuation().unwrap().source_history, before);

    bar.prepare_append_cached(&mut raw, &mut cached).unwrap()
        .reserve(&mut MemoryBudget::host_default()).unwrap().land();
    let after = raw.continuation().unwrap().source_history;
    assert_eq!(after.generation_at(0), before.generation_at(0));
    assert_ne!(after.generation_at(1), after.generation_at(0));
    assert!(after.generation_at(1).is_some());
}

#[test]
fn forming_probe_charges_the_callers_budget_and_reuses_its_generation() {
    let frame = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0, 2.0])], None).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(0));
    assert!(matches!(frame.forming_fold_probe_with_budget(&mut budget), Err(VolasError::Memory(_))));
    assert_eq!(budget.committed(), 0);

    let mut budget = MemoryBudget::host_default();
    let probe = frame.forming_fold_probe_with_budget(&mut budget).unwrap();
    let proof = frame.checkpoint_binding("x".into(), IndicatorOptions::default(), 0, 2).unwrap();
    assert!(budget.committed() > 0);
    assert_eq!((probe.origin(), probe.height()), (1, 1));
    assert!(probe.proves_checkpoint(&proof));
}

#[test]
fn execution_slice_admits_the_directory_and_reports_it_as_resident() {
    let make = |start| DataFrame::new(Vec::new(), Vec::new(), Some(range_index(start, 1))).unwrap();
    let mut frame = make(0).try_clone().unwrap();
    frame.append_new(&make(1)).unwrap();
    let before = frame.continuation().unwrap().source_history;
    let (slice, bytes) = frame.slice_data_for_execution(0, 2, None, 0).unwrap();
    assert!(bytes > 0);
    assert!(slice.source_directory_bytes() > 0);
    assert_eq!(bytes, slice.source_directory_bytes() + frame.index().slice_bytes(0, 2));
    assert_eq!(slice.continuation().unwrap().source_history, before);

    let resident = 64;
    let tight = execution_workspace(resident + bytes - 1);
    assert!(matches!(frame.slice_data_for_execution(0, 2, Some(tight), resident), Err(VolasError::Memory(_))));
    let exact = execution_workspace(resident + bytes);
    let (slice, charged) = frame.slice_data_for_execution(0, 2, Some(exact), resident).unwrap();
    assert_eq!(charged, bytes);
    assert_eq!(slice.continuation().unwrap().source_history, before);

    let index_bytes = frame.index().slice_bytes(1, 2);
    let inline = execution_workspace(index_bytes);
    let (slice, charged) = frame.slice_data_for_execution(1, 2, Some(inline), 0).unwrap();
    assert_eq!(charged, index_bytes);
    assert_eq!(slice.source_directory_bytes(), 0);
    assert_eq!(slice.continuation().unwrap().source_history.generation_at(1), before.generation_at(1));
}

#[test]
fn lead_materialization_spends_the_workspace_on_the_retained_directory() {
    use std::sync::Arc;
    use volas_core::dataframe::lead_frame_in;
    let make = |start, len| {
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0; len])], Some(range_index(start, len))).unwrap()
    };
    let mut fragmented = make(0, 1);
    for start in 1..64 {
        fragmented = fragmented.try_clone().unwrap();
        fragmented.append_new(&make(start, 1)).unwrap();
    }
    let keep_lead = |mut frame: DataFrame| {
        frame.set_computed_column(
            "y", Column::f64(vec![1.0; 64]), Arc::new(()),
            Reach { lookback: 31, resume: 0, continuation: 0, history: History::Window },
            "y".into(), IndicatorOptions::default(),
        ).unwrap();
        let retained = frame.rows(32, 64, &NoReplay).unwrap();
        assert_eq!(retained.lead_rows(), 32);
        retained
    };
    let fragmented = keep_lead(fragmented);
    let contiguous = keep_lead(make(0, 64));
    let expected = fragmented.led(&fragmented, 32).unwrap();
    let directory = expected.source_directory_bytes();
    assert!(directory > 0);
    let limited = execution_workspace(directory - 1);
    assert!(lead_frame_in(&contiguous, 32, &limited, 0).is_ok());
    assert!(matches!(lead_frame_in(&fragmented, 32, &limited, 0), Err(VolasError::Memory(_))));

    let ample = execution_workspace(directory * 2);
    let led = lead_frame_in(&fragmented, 32, &ample, 0).unwrap();
    assert!(led.equals(&expected));
    assert_eq!(led.continuation().unwrap().source_history, expected.continuation().unwrap().source_history);
}
