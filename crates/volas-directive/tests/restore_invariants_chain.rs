//! Decoder-boundary tests for `LiveFrame::restore` multi-node expression chain
//! state (`CarriedState::Chain`) and extra-kernel-word rejection across
//! `state`, `state_before_last`, and `checkpoint.state`.

mod support;
#[path = "support/volasct1.rs"]
mod volasct1;
#[path = "support/chain_and_payload.rs"]
mod chain_and_payload;

use chain_and_payload::{
    grow_single_kernel_word, pack_single_carried, CarriedChainRecord, Volasis1Record,
};
use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget};
use volas_directive::{
    execute, parse, stringify, ContinuationError, LiveFrame, ServiceError,
};
use volasct1::{
    encode_column, CheckpointPayloadRecord, CheckpointRecord, Volasct1Record,
};

fn close_frame(start: i64, values: &[f64]) -> DataFrame {
    let index = Index::new(
        None,
        IndexKind::Range {
            start,
            len: values.len(),
        },
    )
    .expect("range index");
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(values.to_vec())],
        Some(index),
    )
    .expect("frame")
}

fn assert_restore_refused_budget_neutral(
    label: &str,
    data: &DataFrame,
    record: &[u8],
    budget: &mut MemoryBudget,
    check: impl FnOnce(&ServiceError),
) {
    let handle = budget
        .shared_handle()
        .expect("assert_restore_refused_budget_neutral requires a tracked budget");
    let committed = handle.committed();
    let err = match LiveFrame::restore(data.clone(), record, budget) {
        Ok(_) => panic!("case {label}: expected LiveFrame::restore to refuse invalid record"),
        Err(err) => err,
    };
    assert_eq!(
        handle.committed(),
        committed,
        "failed LiveFrame::restore must not leak committed budget"
    );
    check(&err);
}

#[test]
fn chain_node_with_oversized_kernel_is_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let ast = parse("ema:2 - ema:3").unwrap();
    let canonical = stringify(&*ast);
    assert_eq!(canonical, "ema:2-ema:3");

    let mut live =
        LiveFrame::new_in_budget(close_frame(0, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), &mut budget).unwrap();
    live.install_computed(&canonical, (*ast).clone(), Default::default(), &mut budget)
        .unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let encoded = live.encode_continuation(&mut budget).unwrap();
    let base = Volasct1Record::decode(encoded.as_bytes());

    // Sanity check: unmodified chain record restores and equals the original frame.
    let restored = LiveFrame::restore(data.clone(), encoded.as_bytes(), &mut budget).unwrap();
    assert!(restored.frame().equals(live.frame()));

    // 1. Oversized chain node 0: grow stage 0's VOLASIS1 word count by +1 (appending 0.0).
    let mut wider_rec = base.clone();
    let ep = wider_rec.computed[0].state.as_mut().expect("chain state");
    let mut chain = CarriedChainRecord::decode(&ep.state_bytes);
    assert_eq!(chain.stages.len(), 2);
    let mut stage0 = Volasis1Record::unpack(&chain.stages[0].0);
    stage0.words.push(0.0);
    chain.stages[0].0 = stage0.pack();
    ep.state_bytes = chain.encode();
    wider_rec.computed[0].state_before_last = None;
    wider_rec.computed[0].checkpoint = None;

    assert_restore_refused_budget_neutral("oversized node0 word", &data, &wider_rec.encode(), &mut budget, |err| {
        assert!(
            matches!(
                err,
                ServiceError::Continuation(ContinuationError::History { column })
                if *column == canonical
            ),
            "expected History({canonical}) for oversized chain node 0 word count, got {err:?}"
        );
    });

    // 2. Oversized chain node 0: raw trailing 8 zero bytes appended to stage 0 payload.
    let mut trailing_node0 = base;
    let ep = trailing_node0.computed[0].state.as_mut().expect("chain state");
    let mut chain = CarriedChainRecord::decode(&ep.state_bytes);
    chain.stages[0].0.extend_from_slice(&[0u8; 8]);
    ep.state_bytes = chain.encode();
    trailing_node0.computed[0].state_before_last = None;
    trailing_node0.computed[0].checkpoint = None;

    assert_restore_refused_budget_neutral("trailing node0 bytes", &data, &trailing_node0.encode(), &mut budget, |err| {
        assert!(
            matches!(
                err,
                ServiceError::Continuation(ContinuationError::History { column })
                if *column == canonical
            ),
            "expected History({canonical}) for trailing bytes in chain node 0, got {err:?}"
        );
    });
}

#[test]
fn chain_state_invalid_words_metadata_and_tails_are_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let ast = parse("ema:3 - ema:5").unwrap();
    let canonical = stringify(&*ast);
    assert_eq!(canonical, "ema:3-ema:5");

    let prices: Vec<f64> = (1..=12).map(f64::from).collect();
    let mut live = LiveFrame::new_in_budget(close_frame(0, &prices), &mut budget).unwrap();
    live.install_computed(&canonical, (*ast).clone(), Default::default(), &mut budget)
        .unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let encoded = live.encode_continuation(&mut budget).unwrap();
    let base = Volasct1Record::decode(encoded.as_bytes());

    // Positive: unmodified record restores and continues identically after append.
    let mut restored = LiveFrame::restore(data.clone(), encoded.as_bytes(), &mut budget).unwrap();
    assert!(restored.frame().equals(live.frame()));
    restored
        .append_rows(&close_frame(12, &[13.0, 14.0]), &mut budget)
        .unwrap();
    restored.refresh_cached(None, &mut budget).unwrap();
    let full_prices: Vec<f64> = (1..=14).map(f64::from).collect();
    let expected = execute(&close_frame(0, &full_prices), &ast, Default::default()).unwrap();
    assert!(restored.frame().column(&canonical).unwrap().equals(&expected));

    let base_chain =
        CarriedChainRecord::decode(&base.computed[0].state.as_ref().unwrap().state_bytes);

    // Build single-invariant mutations of the chain state bytes.
    let mut stage0_1e300 = base_chain.clone();
    let mut s0 = Volasis1Record::unpack(&stage0_1e300.stages[0].0);
    s0.words[0] = 1e300;
    stage0_1e300.stages[0].0 = s0.pack();

    let mut stage0_word0_plus_1 = base_chain.clone();
    let mut s0 = Volasis1Record::unpack(&stage0_word0_plus_1.stages[0].0);
    s0.words[0] += 1.0;
    stage0_word0_plus_1.stages[0].0 = s0.pack();

    let mut stage0_extra_zero = base_chain.clone();
    let mut s0 = Volasis1Record::unpack(&stage0_extra_zero.stages[0].0);
    s0.words.push(0.0);
    stage0_extra_zero.stages[0].0 = s0.pack();

    let mut bad_next_row_max = base_chain.clone();
    bad_next_row_max.next_row = u64::MAX;

    let mut bad_next_row_plus_1 = base_chain.clone();
    bad_next_row_plus_1.next_row += 1;

    let mut trailing_zero = base_chain.clone();
    trailing_zero.trailing_bytes = 0.0_f64.to_bits().to_le_bytes().to_vec();

    let mut wrong_stage_count_high = base_chain.clone();
    wrong_stage_count_high.stage_count_override = Some(3);

    let mut wrong_stage_count_low = base_chain.clone();
    wrong_stage_count_low.stages.pop();

    let mut wrong_tail_dtype = base_chain.clone();
    wrong_tail_dtype.stages[0].1 = encode_column(&Column::bool(vec![true]), &mut budget);

    let mut oversized_tail = base_chain.clone();
    oversized_tail.stages[0].1 = encode_column(&Column::f64(vec![1.0; 20]), &mut budget);

    let mut unknown_tag = base_chain.clone();
    unknown_tag.tag = 2;

    let single_tag_on_chain = pack_single_carried(&base_chain.stages[0].0);

    let cases: [(&str, Vec<u8>); 12] = [
        ("stage0 word[0] = 1e300", stage0_1e300.encode()),
        ("stage0 word[0] += 1", stage0_word0_plus_1.encode()),
        ("stage0 extra 0.0 word", stage0_extra_zero.encode()),
        ("chain next_row = u64::MAX", bad_next_row_max.encode()),
        ("chain next_row += 1", bad_next_row_plus_1.encode()),
        ("trailing 0.0 after chain", trailing_zero.encode()),
        ("stage_count > plan.nodes", wrong_stage_count_high.encode()),
        ("stage_count < plan.nodes", wrong_stage_count_low.encode()),
        ("stage0 tail wrong dtype", wrong_tail_dtype.encode()),
        ("stage0 tail exceeds plan.span", oversized_tail.encode()),
        ("unknown CarriedState tag 2", unknown_tag.encode()),
        ("Single tag 0 on Chain directive", single_tag_on_chain),
    ];

    for (label, bad_state_bytes) in cases {
        let mut rec = base.clone();
        rec.computed[0].state.as_mut().unwrap().state_bytes = bad_state_bytes;
        rec.computed[0].state_before_last = None;
        assert_restore_refused_budget_neutral(label, &data, &rec.encode(), &mut budget, |err| {
            assert!(
                matches!(
                    err,
                    ServiceError::Continuation(ContinuationError::History { column })
                    if *column == canonical
                ),
                "case {label}: expected History({canonical}), got {err:?}"
            );
        });
    }
}

#[test]
fn extra_kernel_word_is_refused_across_state_state_before_last_and_checkpoint_state() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let base_df = close_frame(0, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    // Single-node directives from test_pickle_admission.py::test_an_extra_kernel_word_is_refused_across_all_state_fields
    for expr in ["ema:3", "ma:2", "mom:2"] {
        let ast = parse(expr).unwrap();
        let canonical = stringify(&*ast);
        let mut live = LiveFrame::new_in_budget(base_df.clone(), &mut budget).unwrap();
        live.install_computed(&canonical, (*ast).clone(), Default::default(), &mut budget)
            .unwrap();
        let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
        let base =
            Volasct1Record::decode(live.encode_continuation(&mut budget).unwrap().as_bytes());
        assert!(base.computed[0].state.is_some());
        assert!(base.computed[0].state_before_last.is_some());

        // 1. Extra kernel word in `state`
        let mut bad_state = base.clone();
        let ep = bad_state.computed[0].state.as_mut().unwrap();
        ep.state_bytes = grow_single_kernel_word(&ep.state_bytes, 0.0);
        assert_restore_refused_budget_neutral(expr, &data, &bad_state.encode(), &mut budget, |err| {
            assert!(
                matches!(
                    err,
                    ServiceError::Continuation(ContinuationError::History { column })
                    if *column == canonical
                ),
                "{expr} state: expected History({canonical}), got {err:?}"
            );
        });

        // 2. Extra kernel word in `state_before_last`
        let mut bad_prev = base.clone();
        let prev = bad_prev.computed[0].state_before_last.as_mut().unwrap();
        prev.state_bytes = grow_single_kernel_word(&prev.state_bytes, 0.0);
        assert_restore_refused_budget_neutral(expr, &data, &bad_prev.encode(), &mut budget, |err| {
            assert!(
                matches!(
                    err,
                    ServiceError::Continuation(ContinuationError::History { column })
                    if *column == canonical
                ),
                "{expr} state_before_last: expected History({canonical}), got {err:?}"
            );
        });

        // 3. Extra kernel word in `checkpoint.state`
        let mut bad_cp = base.clone();
        let prev_ep = base.computed[0].state_before_last.as_ref().unwrap();
        bad_cp.computed[0].checkpoint = Some(CheckpointRecord {
            binding: prev_ep.binding.clone(),
            payload: CheckpointPayloadRecord::State {
                state_bytes: grow_single_kernel_word(&prev_ep.state_bytes, 0.0),
                trailing_bytes: Vec::new(),
            },
        });
        assert_restore_refused_budget_neutral(expr, &data, &bad_cp.encode(), &mut budget, |err| {
            assert!(
                matches!(
                    err,
                    ServiceError::Continuation(ContinuationError::History { column })
                    if *column == canonical
                ),
                "{expr} checkpoint.state: expected History({canonical}), got {err:?}"
            );
        });
    }

    // Also verify all three fields independently on a multi-node chain directive (`ema:2-ema:3`).
    let chain_ast = parse("ema:2 - ema:3").unwrap();
    let chain_name = stringify(&*chain_ast);
    let mut chain_live = LiveFrame::new_in_budget(base_df, &mut budget).unwrap();
    chain_live
        .install_computed(&chain_name, (*chain_ast).clone(), Default::default(), &mut budget)
        .unwrap();
    let chain_data = chain_live.frame().try_clone_in_budget(&mut budget).unwrap();
    let chain_base =
        Volasct1Record::decode(chain_live.encode_continuation(&mut budget).unwrap().as_bytes());
    let grow_chain_stage0 = |bytes: &[u8]| -> Vec<u8> {
        let mut c = CarriedChainRecord::decode(bytes);
        let mut s0 = Volasis1Record::unpack(&c.stages[0].0);
        s0.words.push(0.0);
        c.stages[0].0 = s0.pack();
        c.encode()
    };

    let mut bad_chain_state = chain_base.clone();
    bad_chain_state.computed[0].state.as_mut().unwrap().state_bytes =
        grow_chain_stage0(&chain_base.computed[0].state.as_ref().unwrap().state_bytes);

    let mut bad_chain_prev = chain_base.clone();
    bad_chain_prev.computed[0].state_before_last.as_mut().unwrap().state_bytes =
        grow_chain_stage0(&chain_base.computed[0].state_before_last.as_ref().unwrap().state_bytes);

    let mut bad_chain_cp = chain_base.clone();
    let prev_ep = chain_base.computed[0].state_before_last.as_ref().unwrap();
    bad_chain_cp.computed[0].checkpoint = Some(CheckpointRecord {
        binding: prev_ep.binding.clone(),
        payload: CheckpointPayloadRecord::State {
            state_bytes: grow_chain_stage0(&prev_ep.state_bytes),
            trailing_bytes: Vec::new(),
        },
    });

    for (field, rec) in [
        ("state", bad_chain_state),
        ("state_before_last", bad_chain_prev),
        ("checkpoint.state", bad_chain_cp),
    ] {
        assert_restore_refused_budget_neutral(field, &chain_data, &rec.encode(), &mut budget, |err| {
            assert!(
                matches!(
                    err,
                    ServiceError::Continuation(ContinuationError::History { column })
                    if *column == chain_name
                ),
                "chain {field}: expected History({chain_name}), got {err:?}"
            );
        });
    }
}
