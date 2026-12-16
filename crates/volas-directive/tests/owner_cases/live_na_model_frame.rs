use crate::checkpoint_fixtures as checkpoints;

use std::sync::Arc;

use volas_core::{CellWrite, Column, DType, DataFrame, Index, IndexKind, MaterializationPlan, MemoryBudget, NanPolicy, Scalar, VolasError};
use volas_compute::IndicatorOptions;
use volas_directive::live::{
    CachePublication, CacheStates, Checkpoint, CheckpointPhase, History, LiveFrame, Reach,
    SourceGeneration,
};
use volas_directive::{parse, Ast};

fn dummy_ast() -> Ast {
    (*parse("x").unwrap()).clone()
}

fn range_index(start: i64, len: usize) -> Index {
    Index::new(None, IndexKind::Range { start, len }).unwrap()
}

fn scalars(column: &Column) -> Vec<Scalar> {
    (0..column.len())
        .map(|i| column.numeric_scalar_at(i).unwrap())
        .collect()
}

fn execution_workspace(bytes: u128) -> volas_core::materialization::AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("execution workspace", 0);
    let slot = plan.push_workspace(0, bytes);
    let mut budget = MemoryBudget::host_default();
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    scope.commit();
    workspace
}

#[test]
fn typed_cache_publication_rolls_back_wrong_dtype_and_preserves_valid_nan() {
    let source =
        |values| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap();
    let mut frame = LiveFrame::new(source(vec![1.0])).unwrap();
    let options = IndicatorOptions {
        nan_policy: NanPolicy::Omit,
        ..IndicatorOptions::default()
    };
    let key = Arc::<str>::from("y");
    let source_binding = Some(
        frame
            .checkpoint_binding(key.clone(), options, 0, 1)
            .unwrap(),
    );
    frame
        .publish_computed_in(
            "y",
            CachePublication::Install {
                values: Column::f64(vec![1.0]),
                directive: dummy_ast(),
                reach: Reach {
                    lookback: 0,
                    resume: 0,
                    continuation: 0,
                    history: History::Recursive,
                },
                states: [Some(volas_directive::live::StateBuffer::try_from_in(&[1.0], &mut volas_core::MemoryBudget::host_default()).unwrap()), None],
                anchors: Vec::new(),
                options,
                binding_key: key,
                source_binding,
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    frame.append_rows(&source(vec![2.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let wrong = frame.advance_computed_in("y", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
        session
            .step_words(frame, |_, _, _, next| {
                next[0] = 99.0;
                Ok(Some(Scalar::Bool(true)))
            })
            .map(drop)
    });
    assert!(matches!(wrong, Err(VolasError::DType(_))));
    assert!(!frame.frame().column("y").unwrap().is_valid(1));
    let value = frame
        .advance_computed_in("y", &mut volas_core::MemoryBudget::host_default(), |frame, session| {
            session
                .step_words(frame, |_, words, _, next| {
                    assert_eq!(words, [1.0]);
                    next[0] = 2.0;
                    Ok(Some(Scalar::F64(f64::NAN)))
                })
                .map(drop)
        })
        .unwrap();
    assert!(matches!(value, Some(Scalar::F64(x)) if x.is_nan()));
    assert!(frame.frame().column("y").unwrap().is_valid(1));
}

#[test]
fn checkpoints_share_the_prefix_and_reject_a_different_branch_or_revised_row() {
    let make = |start, values: Vec<f64>| {
        let index = range_index(start, values.len());
        DataFrame::new(vec!["x".into()], vec![Column::f64(values)], Some(index)).unwrap()
    };
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let mut frame = LiveFrame::new(make(0, vec![1.0, 2.0])).unwrap();
    let forming = frame
        .checkpoint_binding(key.clone(), options, 0, 2)
        .unwrap();
    assert_eq!(forming.phase, CheckpointPhase::Forming);
    let mut fork = frame
        .try_clone(&mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!(fork.proves_checkpoint(&forming));

    frame.append_rows(&make(2, vec![3.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    fork.append_rows(&make(2, vec![30.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(frame.proves_checkpoint(&forming) && fork.proves_checkpoint(&forming));
    assert_eq!(
        frame
            .checkpoint_binding(key.clone(), options, 0, 2)
            .unwrap()
            .phase,
        CheckpointPhase::Closed
    );
    let last = frame.checkpoint_binding(key, options, 0, 3).unwrap();
    assert!(!fork.proves_checkpoint(&last));

    frame.append_folded(&make(2, vec![3.0]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(frame.proves_checkpoint(&last));
    frame.append_folded(&make(2, vec![4.0]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(!frame.proves_checkpoint(&last));
    assert!(frame.proves_checkpoint(&forming));
}

#[test]
fn publication_and_forming_rewind_keep_the_closed_proof() {
    let make = |values| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap();
    let mut frame = LiveFrame::new(make(vec![1.0, 2.0, 3.0])).unwrap();
    let foreign = LiveFrame::new(make(vec![1.0, 2.0, 3.0])).unwrap();
    let key: Arc<str> = Arc::from("output");
    let options = IndicatorOptions::default();
    let reach = Reach {
        lookback: 0,
        resume: 0,
        continuation: 0,
        history: History::Recursive,
    };
    let install = |proof| CachePublication::Install {
        values: Column::f64(vec![1.0, 2.0, 3.0]),
        directive: dummy_ast(),
        reach,
        states: [
            Some(volas_directive::live::StateBuffer::try_from_in(&[3.0], &mut volas_core::MemoryBudget::host_default()).unwrap()),
            Some(volas_directive::live::StateBuffer::try_from_in(&[2.0], &mut volas_core::MemoryBudget::host_default()).unwrap()),
        ],
        anchors: Vec::new(),
        options,
        binding_key: key.clone(),
        source_binding: Some(proof),
    };
    let foreign_point = foreign
        .checkpoint_binding(key.clone(), options, 0, 3)
        .unwrap();
    assert!(frame.publish_computed_in("y", install(foreign_point), &mut volas_core::MemoryBudget::host_default()).is_err());
    assert!(!frame.frame().has_column("y"));
    let forming = frame
        .checkpoint_binding(key.clone(), options, 0, 3)
        .unwrap();
    frame
        .publish_computed_in("y", install(forming.clone()), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(frame.computed_options("y"), Some(options));
    let closed = frame.computed_state_binding("y", true).cloned().unwrap();
    assert_eq!(closed.phase, CheckpointPhase::Closed);
    for (binding, bytes) in [(closed.clone(), 2.0), (forming.clone(), 3.0)] {
        let point = Checkpoint::with_state_in(binding, volas_compute::StateWords::from_vec_in(vec![bytes], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        checkpoints::publish_pending(&mut frame, "y", point, &mut MemoryBudget::host_default()).unwrap();
    }
    let wrong = frame
        .checkpoint_binding(Arc::from("wrong"), options, 0, 2)
        .unwrap();
    let wrong = Checkpoint::with_state_in(wrong, volas_compute::StateWords::from_vec_in(vec![2.0], &mut volas_core::MemoryBudget::host_default()).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(checkpoints::publish_pending(&mut frame, "y", wrong, &mut MemoryBudget::host_default()).is_err());
    assert!(frame.has_computed_pending("y", 2));

    frame.append_folded(&make(vec![30.0]), true, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(frame.computed_state_binding("y", false), Some(&closed));
    assert!(frame.computed_state_binding("y", true).is_none());
    assert!(!frame.has_computed_pending("y", 2));
    assert!(!frame.proves_checkpoint(&forming));
}

#[test]
fn cell_and_column_edits_keep_only_the_unchanged_prefix() {
    let mut frame = LiveFrame::new(
        DataFrame::new(
            vec!["x".into()],
            vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let first = frame
        .checkpoint_binding(key.clone(), options, 0, 2)
        .unwrap();
    let last = frame
        .checkpoint_binding(key.clone(), options, 0, 4)
        .unwrap();
    frame
        .apply_cell_writes(
            vec![CellWrite {
                col: 0,
                rows: vec![0, 0, 2],
                values: Column::f64(vec![99.0, 1.0, 30.0]),
            }],
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
    assert!(frame.proves_checkpoint(&first));
    assert!(!frame.proves_checkpoint(&last));
    let still = frame.checkpoint_binding(key, options, 0, 3).unwrap();
    frame.assign_column_with_tf("x", Column::f64(vec![1.0, 2.0, 30.0, 40.0]), None, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!(frame.proves_checkpoint(&first) && frame.proves_checkpoint(&still));
}

#[test]
fn continuation_checks_independent_source_records_and_retains_zero_column_warmup() {
    let options = IndicatorOptions::default();
    let key: Arc<str> = Arc::from("output");
    let reach = Reach {
        lookback: 0,
        resume: 0,
        continuation: 0,
        history: History::Recursive,
    };
    let mut frame =
        LiveFrame::new(DataFrame::from_columns(Vec::new(), Vec::new(), 4).unwrap()).unwrap();
    let proof = frame
        .checkpoint_binding(key.clone(), options, 0, 4)
        .unwrap();
    let boundary = frame
        .checkpoint_binding(key.clone(), options, 0, 2)
        .unwrap();
    assert!(SourceGeneration::from_words([1, 2, 0]).is_err());
    assert_eq!(
        SourceGeneration::from_words(proof.source.words()).unwrap(),
        proof.source
    );
    let raw = Checkpoint::with_raw_in(boundary.clone(), Vec::new(), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(raw.raw_span(), Some((0, 2)));
    assert!(Checkpoint::with_raw_in(boundary, vec![("x".into(), Column::f64(vec![1.0]))], &mut volas_core::MemoryBudget::host_default()).is_err());
    frame
        .publish_computed_in(
            "y",
            CachePublication::Install {
                values: Column::f64(vec![0.0; 4]),
                directive: dummy_ast(),
                reach,
                states: [
                    Some(volas_directive::live::StateBuffer::try_from_in(&[4.0], &mut volas_core::MemoryBudget::host_default()).unwrap()),
                    Some(volas_directive::live::StateBuffer::try_from_in(&[3.0], &mut volas_core::MemoryBudget::host_default()).unwrap()),
                ],
                anchors: Vec::new(),
                options,
                binding_key: key.clone(),
                source_binding: Some(proof.clone()),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    {
        let boundary = raw.clone();
        crate::live::active_boundary_fixtures::seed(&mut frame, "y", boundary, &mut volas_core::MemoryBudget::host_default())
    }.unwrap();
    let left = frame.slice_rows(2, 4, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(left.computed_checkpoint("y"), Some(&raw));
    assert_eq!(left.computed_state_binding("y", false), Some(&proof));
    let cropped = frame.slice_rows(0, 3, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(cropped.computed_state_binding("y", false).is_none());
    assert!(!cropped.proves_checkpoint(&proof));
    assert_eq!(
        cropped
            .checkpoint_binding(key, options, 0, 3)
            .unwrap()
            .phase,
        CheckpointPhase::Forming
    );

    let rebuild = |carried| {
        LiveFrame::new(
            DataFrame::new(
                left.frame().names().to_vec(),
                left.frame().columns().to_vec(),
                Some((**left.frame().index()).clone()),
            )
            .unwrap(),
        )
        .unwrap()
        .with_continuation(carried, |_| Ok((dummy_ast(), reach)), |_, _| true, volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default())
    };
    let current = left.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(
        rebuild(current.clone()).unwrap().continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(),
        current
    );
    let mut bad = current.clone();
    bad.computed[0].state.as_mut().unwrap().binding.source =
        SourceGeneration::from_words([83, 59, 12]).unwrap();
    assert!(rebuild(bad).is_err());
    let mut bad = current;
    bad.source_history.spans.clear();
    assert!(rebuild(bad).is_err());
}

#[test]
fn row_publication_requires_the_candidate_range_and_options_before_writing() {
    let mut frame = LiveFrame::new(
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0, 2.0])], None).unwrap(),
    )
    .unwrap();
    let key: Arc<str> = Arc::from("output");
    let options = IndicatorOptions::default();
    let reach = Reach {
        lookback: 0,
        resume: 0,
        continuation: 0,
        history: History::Recursive,
    };
    let source_binding = Some(
        frame
            .checkpoint_binding(key.clone(), options, 0, 2)
            .unwrap(),
    );
    frame
        .publish_computed_in(
            "y",
            CachePublication::Install {
                values: Column::f64(vec![10.0, 20.0]),
                directive: dummy_ast(),
                reach,
                states: [None, None],
                anchors: Vec::new(),
                options,
                binding_key: key.clone(),
                source_binding,
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let tail = Column::f64(vec![21.0]);
    let rows = |proof| CachePublication::Rows {
        from: 1,
        tail: &tail,
        continues: false,
        states: CacheStates::Words([Some(vec![21.0]), None]),
        anchors: Vec::new(),
        pending: None,
        source_binding: proof,
    };
    let wrong_end = frame
        .checkpoint_binding(key.clone(), options, 0, 1)
        .unwrap();
    let wrong_options = IndicatorOptions {
        nan_policy: NanPolicy::Omit,
        ..options
    };
    let wrong_options = frame
        .checkpoint_binding(key.clone(), wrong_options, 0, 2)
        .unwrap();
    for proof in [None, Some(wrong_end), Some(wrong_options)] {
        assert!(frame.publish_computed_in("y", rows(proof), &mut volas_core::MemoryBudget::host_default()).is_err());
        assert_eq!(
            scalars(frame.frame().column("y").unwrap()),
            [Scalar::F64(10.0), Scalar::F64(20.0)]
        );
        assert!(frame.computed_state_binding("y", false).is_none());
    }
    let expected = frame.checkpoint_binding(key, options, 0, 2).unwrap();
    frame
        .publish_computed_in("y", rows(Some(expected.clone())), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert_eq!(frame.computed_state_binding("y", false), Some(&expected));
    assert_eq!(
        scalars(frame.frame().column("y").unwrap()),
        [Scalar::F64(10.0), Scalar::F64(21.0)]
    );
}

#[test]
fn positional_append_keeps_proof_until_a_covered_cell_changes() {
    let make = |values| DataFrame::new(vec!["x".into()], vec![Column::f64(values)], None).unwrap();
    let mut frame = LiveFrame::new(make(vec![1.0, 2.0])).unwrap();
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let first = frame
        .checkpoint_binding(key.clone(), options, 0, 1)
        .unwrap();
    let forming = frame
        .checkpoint_binding(key.clone(), options, 0, 2)
        .unwrap();
    frame
        .publish_computed_in(
            "y",
            CachePublication::Install {
                values: Column::f64(vec![10.0, 20.0]),
                directive: dummy_ast(),
                reach: Reach {
                    lookback: 0,
                    resume: 0,
                    continuation: 0,
                    history: History::Recursive,
                },
                states: [Some(volas_directive::live::StateBuffer::try_from_in(&[20.0], &mut volas_core::MemoryBudget::host_default()).unwrap()), None],
                anchors: Vec::new(),
                options,
                binding_key: key.clone(),
                source_binding: Some(forming.clone()),
            },
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();

    frame.append_rows(&make(vec![3.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(frame.proves_checkpoint(&forming));
    let closed = frame.computed_state_binding("y", false).unwrap();
    assert_eq!(closed.phase, CheckpointPhase::Closed);
    assert_eq!(closed.source, forming.source);
    let appended = frame.checkpoint_binding(key, options, 0, 3).unwrap();
    assert!(frame.proves_checkpoint(&appended));

    frame
        .apply_cell_writes(
            vec![CellWrite {
                col: 0,
                rows: vec![1],
                values: Column::f64(vec![4.0]),
            }],
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
    assert!(frame.proves_checkpoint(&first));
    assert!(!frame.proves_checkpoint(&forming));
    assert!(!frame.proves_checkpoint(&appended));
}

#[test]
fn same_label_append_revises_the_forming_row_before_sealing_it() {
    let make = |labels: Vec<i64>, values| {
        let index = Index::new(None, IndexKind::Int64(labels.into())).unwrap();
        DataFrame::new(vec!["x".into()], vec![Column::f64(values)], Some(index)).unwrap()
    };
    let mut frame = LiveFrame::new(make(vec![10, 20], vec![1.0, 0.0])).unwrap();
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let first = frame
        .checkpoint_binding(key.clone(), options, 0, 1)
        .unwrap();
    let forming = frame
        .checkpoint_binding(key.clone(), options, 0, 2)
        .unwrap();

    frame.append_rows(&make(vec![20], vec![0.0]), &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(frame.proves_checkpoint(&forming));
    frame
        .append_rows(&make(vec![20, 30], vec![-0.0, 3.0]), &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!(frame.proves_checkpoint(&first));
    assert!(!frame.proves_checkpoint(&forming));
    assert_eq!(
        frame.frame().column("x").unwrap().as_f64().unwrap()[1].to_bits(),
        (-0.0f64).to_bits()
    );
    let revised = frame
        .checkpoint_binding(key.clone(), options, 0, 2)
        .unwrap();
    let appended = frame.checkpoint_binding(key, options, 0, 3).unwrap();
    assert_eq!(revised.phase, CheckpointPhase::Closed);
    assert_ne!(revised.source, appended.source);
}

#[test]
fn folded_forming_row_keeps_proof_for_identical_validity_and_value_bits() {
    let make = |column| DataFrame::new(vec!["x".into()], vec![column], None).unwrap();
    let nan = f64::from_bits(0x7ff8_0000_0000_0001);
    let mut frame = LiveFrame::new(make(Column::f64(vec![nan]))).unwrap();
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let forming = frame
        .checkpoint_binding(key.clone(), options, 0, 1)
        .unwrap();
    frame
        .append_folded(&make(Column::f64(vec![nan])), true, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!(frame.proves_checkpoint(&forming));
    frame
        .append_folded(
            &make(Column::f64(vec![f64::from_bits(nan.to_bits() + 1)])),
            true,
         &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!(!frame.proves_checkpoint(&forming));
    let valid = frame
        .checkpoint_binding(key.clone(), options, 0, 1)
        .unwrap();
    frame
        .append_folded(&make(Column::na_of(DType::F64, 1).unwrap()), true, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!(!frame.proves_checkpoint(&valid));
    let missing = frame.checkpoint_binding(key, options, 0, 1).unwrap();
    frame
        .append_folded(&make(Column::na_of(DType::F64, 1).unwrap()), true, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    assert!(frame.proves_checkpoint(&missing));
}

#[test]
fn append_new_prices_a_fork_even_without_column_or_index_growth() {
    let make = |start| DataFrame::new(Vec::new(), Vec::new(), Some(range_index(start, 1))).unwrap();
    let mut frame = LiveFrame::new(make(0))
        .unwrap()
        .try_clone(&mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let incoming = make(1);
    let key: Arc<str> = Arc::from("y");
    let options = IndicatorOptions::default();
    let forming = frame
        .checkpoint_binding(key.clone(), options, 0, 1)
        .unwrap();

    frame.append_rows(&incoming, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(frame.proves_checkpoint(&forming));
    let appended = frame.checkpoint_binding(key, options, 0, 2).unwrap();
    assert_ne!(appended.source, forming.source);

    // Slicing the forked multi-span directory into a zero-cap budget refuses before allocating.
    let mut zero = MemoryBudget::with_cap(Some(0));
    assert!(matches!(
        frame.slice_rows(0, 2, &mut zero),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(zero.committed(), 0);
}

#[test]
fn execution_slice_admits_the_directory_and_reports_it_as_resident() {
    let make = |start| DataFrame::new(Vec::new(), Vec::new(), Some(range_index(start, 1))).unwrap();
    let mut frame = LiveFrame::new(make(0))
        .unwrap()
        .try_clone(&mut volas_core::MemoryBudget::host_default())
        .unwrap();
    frame.append_rows(&make(1), &mut volas_core::MemoryBudget::host_default()).unwrap();
    let before = frame.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history;

    // LiveFrame::slice_rows_in_budget admits the multi-span source directory into the caller's budget.
    let mut measure = MemoryBudget::host_default();
    let sliced = frame.slice_rows(0, 2, &mut measure).unwrap();
    let dir_bytes = measure.committed();
    assert!(dir_bytes > 0);
    assert_eq!(sliced.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap().source_history, before);
    let mut tight_budget = MemoryBudget::with_cap(Some(dir_bytes as u64 - 1));
    assert!(matches!(
        frame.slice_rows(0, 2, &mut tight_budget),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight_budget.committed(), 0);

    // Pure DataFrame::slice_data_for_execution admits index slice bytes against AdmittedWorkspace.
    let index_bytes = frame.frame().index().slice_bytes(0, 2);
    let host_ws = volas_core::MemoryBudget::host_default().workspace("frame slice");
    let (_, bytes) = frame
        .frame()
        .slice_data_for_execution(0, 2, &host_ws, 0)
        .unwrap();
    assert_eq!(bytes, index_bytes);
    let resident = 64;
    if index_bytes > 0 {
        let tight = execution_workspace(resident + bytes - 1);
        assert!(matches!(
            frame
                .frame()
                .slice_data_for_execution(0, 2, &tight, resident),
            Err(VolasError::Memory(_))
        ));
    }
    let exact = execution_workspace(resident + bytes);
    let (_, charged) = frame
        .frame()
        .slice_data_for_execution(0, 2, &exact, resident)
        .unwrap();
    assert_eq!(charged, bytes);
}

#[test]
fn forming_probe_charges_the_callers_budget_and_reuses_its_generation() {
    let frame = LiveFrame::new(
        DataFrame::new(vec!["x".into()], vec![Column::f64(vec![1.0, 2.0])], None).unwrap(),
    )
    .unwrap();
    let mut budget = MemoryBudget::with_cap(Some(0));
    assert!(matches!(
        frame.slice_rows(1, 2, &mut budget),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(budget.committed(), 0);

    let mut budget = MemoryBudget::host_default();
    let probe = frame.slice_rows(1, 2, &mut budget).unwrap();
    let proof = frame
        .checkpoint_binding("x".into(), IndicatorOptions::default(), 0, 2)
        .unwrap();
    assert!(budget.committed() > 0);
    assert_eq!((probe.origin(), probe.height()), (1, 1));
    assert!(probe.proves_checkpoint(&proof));
}
