//! Decoder-boundary tests for `LiveFrame::restore`:
//! 1. Raw-warmup checkpoint payload preservation and corruption rejection
//!    (`test_na_model_export.py:617-642`).
//! 2. Semantic source-history, binding, options, phase, endpoint, and word
//!    tamper rejection (`test_na_model_export.py:705-725` / HEAD 768-824).
//! 3. Endpoint-only continuation promotion when re-windowing a truncated frame
//!    (`test_na_model_execution.py:137-146`).

mod support;
#[path = "support/volasct1.rs"]
mod volasct1;
#[path = "support/chain_and_payload.rs"]
mod chain_and_payload;

use chain_and_payload::{
    clear_first_endpoint_binding_slice, corrupt_column_record_validity_flag,
    omit_volasct1_section, pack_single_carried, set_single_kernel_word,
    truncate_column_record_mask, truncate_single_kernel_words, unpack_single_carried,
};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::{Column, DType, DataFrame, Index, IndexKind, MemoryBudget, NanPolicy, Validity};
use volas_directive::{
    execute, parse, stringify, BoundedLookback, BoundedOptions, ContinuationError, LiveFrame,
    ServiceError,
};
use volasct1::{
    encode_column, CheckpointBindingRecord, CheckpointPayloadRecord, CheckpointRecord,
    Volasct1Record,
};

fn close_f64_frame(start: i64, values: &[f64]) -> DataFrame {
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

fn close_f32_masked_frame(start: i64, values: &[f32], valid: &[bool]) -> DataFrame {
    let index = Index::new(
        None,
        IndexKind::Range {
            start,
            len: values.len(),
        },
    )
    .expect("range index");
    let validity = if valid.iter().all(|&v| v) {
        Validity::dense()
    } else {
        Validity::from_valid_iter(valid.len(), valid.iter().copied()).expect("validity")
    };
    let col = Column::from_f32_buffer(values.to_vec().into(), validity).expect("f32 col");
    DataFrame::new(vec!["close".into()], vec![col], Some(index)).expect("frame")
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

fn assert_f64_bits_and_validity_equal(actual: &Column, expected: &Column) {
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.dtype(), expected.dtype());
    let a = actual.as_f64().expect("actual f64");
    let e = expected.as_f64().expect("expected f64");
    for i in 0..actual.len() {
        assert_eq!(
            actual.is_valid(i),
            expected.is_valid(i),
            "validity mismatch at row {i}"
        );
        if actual.is_valid(i) {
            assert_eq!(
                a[i].to_bits(),
                e[i].to_bits(),
                "bit mismatch at row {i}: actual={} expected={}",
                a[i],
                e[i]
            );
        }
    }
}

#[test]
fn raw_warmup_checkpoint_keeps_native_columns_resumes_and_refuses_corrupt_payloads() {
    let (_budget_handle, mut budget) = support::tracked_budget();

    for directive in ["ema:4", "ema:4@(1)"] {
        let ast = parse(directive).unwrap();
        let canonical = stringify(&*ast);
        let init_df = close_f32_masked_frame(
            0,
            &[1.0, 0.0, 3.0, 4.0, 5.0],
            &[true, false, true, true, true],
        );
        let mut frame = LiveFrame::new_in_budget(init_df, &mut budget).unwrap();
        frame
            .install_computed(&canonical, (*ast).clone(), Default::default(), &mut budget)
            .unwrap();

        let whole_bytes = frame.encode_continuation(&mut budget).unwrap();
        let whole_rec = Volasct1Record::decode(whole_bytes.as_bytes());
        let start: usize = 2;

        // Build held tail DataFrame [start..5] with native float32 close and computed column.
        let tail_close = Column::f32(vec![3.0, 4.0, 5.0]);
        let full_comp = frame.frame().column(&canonical).unwrap();
        let tail_comp_vals: Vec<f64> = full_comp.as_f64().unwrap()[start..].to_vec();
        let tail_comp_valid: Vec<bool> = (start..5).map(|i| full_comp.is_valid(i)).collect();
        let tail_comp_validity = if tail_comp_valid.iter().all(|&v| v) {
            Validity::dense()
        } else {
            Validity::from_valid_iter(tail_comp_valid.len(), tail_comp_valid).unwrap()
        };
        let tail_comp = Column::from_f64_buffer(tail_comp_vals.into(), tail_comp_validity).unwrap();
        let held_df = DataFrame::new(
            vec!["close".into(), canonical.clone()],
            vec![tail_close, tail_comp],
            Some(Index::new(None, IndexKind::Range { start: start as i64, len: 3 }).unwrap()),
        )
        .unwrap();

        // Build raw-warmup checkpoint covering 0..2.
        let raw_close_col = Column::from_f32_buffer(
            vec![1.0_f32, 0.0_f32].into(),
            Validity::from_valid_iter(2, [true, false]).unwrap(),
        )
        .unwrap();
        let raw_close_bytes = encode_column(&raw_close_col, &mut budget);
        let raw_cols = if directive == "ema:4" {
            vec![("close".into(), raw_close_bytes.clone())]
        } else {
            vec![]
        };

        let gen = whole_rec
            .source_history
            .iter()
            .find(|g| g.start <= (start as u64 - 1) && (start as u64 - 1) < g.end)
            .expect("source generation for warmup")
            .clone();
        let binding = CheckpointBindingRecord {
            key: whole_rec.computed[0].binding_key.clone(),
            options: whole_rec.computed[0].options,
            history_start: 0,
            covered_start: 0,
            covered_end: start as u64,
            forming: false,
            generations: vec![volasct1::GenerationSpanRecord {
                start: 0,
                end: start as u64,
                words: gen.words,
            }],
        };
        let checkpoint = CheckpointRecord {
            binding: binding.clone(),
            payload: CheckpointPayloadRecord::Raw(raw_cols.clone()),
        };

        let mut rec = whole_rec.clone();
        rec.rebind_frame(&held_df, &[&canonical], &mut budget);
        rec.coords.origin = start as u64;
        rec.coords.lead_rows = 0;
        rec.lead.clear();
        rec.cover_source_history(start as u64, 5);
        rec.computed[0].valid_rows = 3;
        rec.computed[0].since = 0;
        rec.computed[0].state = None;
        rec.computed[0].state_before_last = None;
        rec.computed[0].checkpoint = Some(checkpoint.clone());
        rec.computed[0].lost = None;

        // Positive round-trip: restore -> re-encode -> verify raw checkpoint preserved natively.
        let mut restored = LiveFrame::restore(held_df.clone(), &rec.encode(), &mut budget)
            .unwrap_or_else(|e| panic!("{directive}: raw warmup restore failed: {e:?}"));
        let reencoded = restored.encode_continuation(&mut budget).unwrap();
        let saved = Volasct1Record::decode(reencoded.as_bytes());
        let saved_cp = saved.computed[0].checkpoint.as_ref().expect("saved raw checkpoint");
        assert_eq!(saved_cp.binding.covered_start, 0);
        assert_eq!(saved_cp.binding.covered_end, start as u64);
        assert!(!saved_cp.binding.forming);
        let CheckpointPayloadRecord::Raw(saved_raw) = &saved_cp.payload else {
            panic!("{directive}: expected Raw checkpoint payload");
        };
        if directive == "ema:4" {
            assert_eq!(saved_raw.len(), 1);
            assert_eq!(saved_raw[0].0, "close");
            let decoded_col = Column::decode_record(&saved_raw[0].1, &mut budget).unwrap();
            assert_eq!(decoded_col.dtype(), DType::F32);
            assert_eq!(decoded_col.len(), 2);
            assert!(decoded_col.is_valid(0));
            assert!(!decoded_col.is_valid(1));

            // Negative raw-warmup checkpoint payload corruptions:
            // 1. Wrong dtype: float64 instead of float32.
            let wrong_dtype_col = Column::from_f64_buffer(
                vec![1.0_f64, 0.0_f64].into(),
                Validity::from_valid_iter(2, [true, false]).unwrap(),
            )
            .unwrap();
            let wrong_dtype_bytes = encode_column(&wrong_dtype_col, &mut budget);

            // 2. Short validity mask (1 validity byte dropped from encoded Column record).
            let short_mask_bytes = truncate_column_record_mask(&raw_close_bytes);

            // 3. Invalid validity flag byte (2 instead of 0/1).
            let invalid_flag_bytes = corrupt_column_record_validity_flag(&raw_close_bytes, 0, 2);

            // 4. Trailing garbage byte on encoded raw column record.
            let mut trailing_col_bytes = raw_close_bytes.clone();
            trailing_col_bytes.push(0);

            for (label, bad_col_bytes) in [
                ("short validity mask", short_mask_bytes),
                ("invalid validity flag byte", invalid_flag_bytes),
                ("trailing byte in raw column record", trailing_col_bytes),
                ("wrong dtype (float64 for float32)", wrong_dtype_bytes),
            ] {
                let mut bad = rec.clone();
                bad.computed[0].checkpoint = Some(CheckpointRecord {
                    binding: binding.clone(),
                    payload: CheckpointPayloadRecord::Raw(vec![("close".into(), bad_col_bytes)]),
                });
                assert_restore_refused_budget_neutral(label, &held_df, &bad.encode(), &mut budget, |err| {
                    assert!(
                        matches!(err, ServiceError::Continuation(_)),
                        "raw warmup case {label}: expected Continuation refusal, got {err:?}"
                    );
                });
            }
        } else {
            assert!(saved_raw.is_empty());
        }

        // Positive resume: append [6.0, NA, 8.0] (float32) to both and compare bit-for-bit.
        let suffix = close_f32_masked_frame(5, &[6.0, 0.0, 8.0], &[true, false, true]);
        frame.append_rows(&suffix, &mut budget).unwrap();
        frame.refresh_cached(None, &mut budget).unwrap();
        restored.append_rows(&suffix, &mut budget).unwrap();
        restored.refresh_cached(None, &mut budget).unwrap();

        let expected_full = frame.frame().column(&canonical).unwrap();
        let expected_tail_vals = expected_full.as_f64().unwrap()[start..].to_vec();
        let expected_tail_valid: Vec<bool> =
            (start..expected_full.len()).map(|i| expected_full.is_valid(i)).collect();
        let expected_tail_validity = if expected_tail_valid.iter().all(|&v| v) {
            Validity::dense()
        } else {
            Validity::from_valid_iter(expected_tail_valid.len(), expected_tail_valid).unwrap()
        };
        let expected_tail =
            Column::from_f64_buffer(expected_tail_vals.into(), expected_tail_validity).unwrap();
        assert_f64_bits_and_validity_equal(
            restored.frame().column(&canonical).unwrap(),
            &expected_tail,
        );
    }
}

#[test]
fn invalid_source_history_missing_section_and_column_dtype_are_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let directive = "ema:3";
    let ast = parse(directive).unwrap();
    let mut live =
        LiveFrame::new_in_budget(close_f64_frame(0, &[1.0, 2.0, 3.0, 4.0, 5.0]), &mut budget).unwrap();
    live.install_computed(directive, (*ast).clone(), Default::default(), &mut budget)
        .unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let encoded = live.encode_continuation(&mut budget).unwrap();
    let base = Volasct1Record::decode(encoded.as_bytes());

    // 1. Empty source_history -> Malformed
    let mut empty_hist = base.clone();
    empty_hist.source_history.clear();
    assert_restore_refused_budget_neutral("empty source_history", &data, &empty_hist.encode(), &mut budget, |err| {
        assert!(
            matches!(err, ServiceError::Continuation(ContinuationError::Malformed)),
            "empty source_history: expected Malformed, got {err:?}"
        );
    });

    // 2. Duplicate source_history -> Malformed
    let mut dup_hist = base.clone();
    let first_span = dup_hist.source_history[0].clone();
    dup_hist.source_history.push(first_span);
    assert_restore_refused_budget_neutral("duplicate source_history", &data, &dup_hist.encode(), &mut budget, |err| {
        assert!(
            matches!(err, ServiceError::Continuation(ContinuationError::Malformed)),
            "duplicate source_history: expected Malformed, got {err:?}"
        );
    });

    // 3. Mismatched source_history generation (sequence + 1) -> History("ema:3")
    let mut mismatch_hist = base.clone();
    mismatch_hist.source_history[0].words[2] += 1;
    assert_restore_refused_budget_neutral("mismatched source_history", &data, &mismatch_hist.encode(), &mut budget, |err| {
        assert!(
            matches!(
                err,
                ServiceError::Continuation(ContinuationError::History { column })
                if column == directive
            ),
            "mismatched source_history generation: expected History({directive}), got {err:?}"
        );
    });

    // 4. Missing TAG_SOURCE_GENERATIONS section (valid envelope + digest) -> Malformed
    let without_history = omit_volasct1_section(encoded.as_bytes(), 3);
    assert_restore_refused_budget_neutral("missing source_history section", &data, &without_history, &mut budget, |err| {
        assert!(
            matches!(err, ServiceError::Continuation(ContinuationError::Malformed)),
            "missing source_history section: expected Malformed, got {err:?}"
        );
    });

    // 5. Physical column dtype mismatch (`close` cast to float32 vs float64 binding) -> Binding("close")
    let f32_close_df = DataFrame::new(
        data.names().to_vec(),
        vec![
            Column::f32(vec![1.0, 2.0, 3.0, 4.0, 5.0]),
            data.columns()[1].clone(),
        ],
        Some((**data.index()).clone()),
    )
    .unwrap();
    assert_restore_refused_budget_neutral("f32 close vs f64 binding", &f32_close_df, encoded.as_bytes(), &mut budget, |err| {
        assert!(
            matches!(
                err,
                ServiceError::Continuation(ContinuationError::Binding { column })
                if column == "close"
            ),
            "float32 close vs float64 binding: expected Binding(close), got {err:?}"
        );
    });

    // Positive: unmodified record still restores with exact baseline values.
    let restored = LiveFrame::restore(data, encoded.as_bytes(), &mut budget).unwrap();
    assert_f64_bits_and_validity_equal(
        restored.frame().column(directive).unwrap(),
        live.frame().column(directive).unwrap(),
    );
}

#[test]
fn invalid_computed_binding_history_phase_endpoint_and_words_are_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let directive = "ema:3";
    let ast = parse(directive).unwrap();
    let mut live =
        LiveFrame::new_in_budget(close_f64_frame(0, &[1.0, 2.0, 3.0, 4.0, 5.0]), &mut budget).unwrap();
    live.install_computed(directive, (*ast).clone(), Default::default(), &mut budget)
        .unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let encoded = live.encode_continuation(&mut budget).unwrap();
    let base = Volasct1Record::decode(encoded.as_bytes());
    let ep_state = base.computed[0].state.as_ref().expect("state");
    let ep_prev = base.computed[0]
        .state_before_last
        .as_ref()
        .expect("state_before_last");
    let start = ep_state.binding.covered_start;
    let end = ep_state.binding.covered_end;
    assert!(ep_state.binding.forming);
    assert!(!ep_prev.binding.forming);

    // 1. Entry binding_key = "another directive"
    let mut bad_bkey = base.clone();
    bad_bkey.computed[0].binding_key = "another directive".into();

    // 2. Entry options changed (nan_policy = Omit)
    let mut bad_entry_opts = base.clone();
    bad_entry_opts.computed[0].options[0] = NanPolicy::Omit.code();

    // 3. Swapped state = state_before_last with state_before_last = None
    let mut swapped_state = base.clone();
    swapped_state.computed[0].state = Some(ep_prev.clone());
    swapped_state.computed[0].state_before_last = None;

    // 4. Swapped state_before_last = state
    let mut swapped_prev = base.clone();
    swapped_prev.computed[0].state_before_last = Some(ep_state.clone());

    // 5. Endpoint binding source generation sequence + 1
    let mut bad_ep_gen_inc = base.clone();
    bad_ep_gen_inc.computed[0].state.as_mut().unwrap().binding.generations[0].words[2] += 1;

    // 6. Endpoint binding source generation sequence = 0
    let mut bad_ep_gen_zero = base.clone();
    bad_ep_gen_zero.computed[0].state.as_mut().unwrap().binding.generations[0].words[2] = 0;

    // 7. Endpoint binding options changed (nan_policy = Omit)
    let mut bad_ep_opts = base.clone();
    bad_ep_opts.computed[0].state.as_mut().unwrap().binding.options[0] = NanPolicy::Omit.code();

    // 8. Endpoint binding history_start = start + 1
    let mut bad_hist_start = base.clone();
    bad_hist_start.computed[0].state.as_mut().unwrap().binding.history_start = start + 1;

    // 9. Endpoint binding covered = (start, end - 1), phase = closed
    let mut bad_cov_short = base.clone();
    let b = &mut bad_cov_short.computed[0].state.as_mut().unwrap().binding;
    b.covered_end = end - 1;
    b.forming = false;

    // 10. Endpoint binding covered = (start, end + 1)
    let mut bad_cov_long = base.clone();
    bad_cov_long.computed[0].state.as_mut().unwrap().binding.covered_end = end + 1;

    // 11. Endpoint binding phase = closed on forming endpoint
    let mut bad_phase = base.clone();
    bad_phase.computed[0].state.as_mut().unwrap().binding.forming = false;

    // 12. Endpoint state word 0 = NaN
    let mut bad_word_nan = base.clone();
    let ep = bad_word_nan.computed[0].state.as_mut().unwrap();
    ep.state_bytes = set_single_kernel_word(&ep.state_bytes, 0, f64::NAN);

    // 13. Endpoint state words truncated by 1 word
    let mut bad_word_trunc = base.clone();
    let ep = bad_word_trunc.computed[0].state.as_mut().unwrap();
    ep.state_bytes = truncate_single_kernel_words(&ep.state_bytes, 1);

    // 14. Endpoint state payload byte length halved (binary analog of float32 / wrong-shape words)
    let mut bad_word_half_bytes = base.clone();
    let ep = bad_word_half_bytes.computed[0].state.as_mut().unwrap();
    let inner = unpack_single_carried(&ep.state_bytes);
    ep.state_bytes = pack_single_carried(&inner[..inner.len() / 2]);

    let table: [(&str, Vec<u8>); 15] = [
        ("entry binding_key mismatch", bad_bkey.encode()),
        ("entry options mismatch", bad_entry_opts.encode()),
        (
            "missing endpoint binding",
            clear_first_endpoint_binding_slice(encoded.as_bytes()),
        ),
        ("state = state_before_last", swapped_state.encode()),
        ("state_before_last = state", swapped_prev.encode()),
        ("endpoint binding source sequence + 1", bad_ep_gen_inc.encode()),
        ("endpoint binding source sequence = 0", bad_ep_gen_zero.encode()),
        ("endpoint binding options mismatch", bad_ep_opts.encode()),
        ("endpoint binding history_start + 1", bad_hist_start.encode()),
        ("endpoint binding covered short + closed", bad_cov_short.encode()),
        ("endpoint binding covered past end", bad_cov_long.encode()),
        ("endpoint binding phase = closed on forming", bad_phase.encode()),
        ("endpoint state word 0 = NaN", bad_word_nan.encode()),
        ("endpoint state words truncated", bad_word_trunc.encode()),
        ("endpoint state payload half-bytes", bad_word_half_bytes.encode()),
    ];

    for (label, tampered_bytes) in table {
        assert_restore_refused_budget_neutral(label, &data, &tampered_bytes, &mut budget, |err| {
            assert!(
                matches!(err, ServiceError::Continuation(_)),
                "case {label}: expected Continuation refusal, got {err:?}"
            );
        });
    }

    // Positive: overwriting `close` with float32 marks stale_by_write, survives restore,
    // and refreshes to match direct execution.
    live.assign_column("close", Column::f32(vec![1.0, 2.0, 3.0, 4.0, 5.0]), &mut budget)
        .unwrap();
    assert_eq!(live.stale_cause(), Some("a column write"));
    let stale_data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let stale_enc = live.encode_continuation(&mut budget).unwrap();
    let mut restored_stale =
        LiveFrame::restore(stale_data, stale_enc.as_bytes(), &mut budget).unwrap();
    assert_eq!(restored_stale.stale_cause(), Some("a column write"));
    restored_stale.refresh_cached(None, &mut budget).unwrap();
    let expected_f32 = execute(
        &DataFrame::new(
            vec!["close".into()],
            vec![Column::f32(vec![1.0, 2.0, 3.0, 4.0, 5.0])],
            None,
        )
        .unwrap(),
        &ast,
        Default::default(),
    )
    .unwrap();
    assert_f64_bits_and_validity_equal(
        restored_stale.frame().column(directive).unwrap(),
        &expected_f32,
    );
}

#[test]
fn endpoint_only_continuation_promotes_to_checkpoint_when_rewindowed() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let directive = "ema:3";
    let ast = parse(directive).unwrap();
    let options = IndicatorOptions {
        nan_policy: NanPolicy::Omit,
        recursive_clock: Clock::Positions,
        window_clock: Clock::Observations,
    };
    let seed = [2.0, 4.0, f64::NAN, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0];
    let source = LiveFrame::bounded(
        close_f64_frame(0, &seed),
        3,
        &[directive],
        options,
        &mut budget,
    )
    .unwrap();
    assert_eq!(source.height(), 5);

    // Decode VOLASCT1 and keep the computed endpoint as the ONLY continuation
    // for the truncated history (clear checkpoint and window).
    let src_data = source.frame().try_clone_in_budget(&mut budget).unwrap();
    let src_enc = source.encode_continuation(&mut budget).unwrap();
    let mut rec = Volasct1Record::decode(src_enc.as_bytes());
    let cached = &mut rec.computed[0];
    assert!(
        cached.since < rec.coords.origin - rec.coords.lead_rows,
        "expected truncated history before retained window"
    );
    let endpoint_binding = cached.state.as_ref().expect("endpoint state").binding.clone();
    assert_eq!(endpoint_binding.options[0], NanPolicy::Omit.code());
    assert_eq!(endpoint_binding.options[1], Clock::Positions.code());
    cached.checkpoint = None;
    rec.coords.window = None;

    let endpoint_only = LiveFrame::restore(src_data, &rec.encode(), &mut budget)
        .expect("endpoint-only truncated frame must restore");
    let spec = BoundedOptions::new(3, BoundedLookback::Count(2), IndicatorOptions::default())
        .expect("bounded options");
    let bounded = endpoint_only
        .into_bounded(spec, None, &mut budget)
        .expect("re-windowing endpoint-only frame must succeed");

    // Verify the endpoint was promoted to a checkpoint with the original bound options.
    let bounded_enc = bounded.encode_continuation(&mut budget).unwrap();
    let bounded_rec = Volasct1Record::decode(bounded_enc.as_bytes());
    let promoted_cp = bounded_rec.computed[0]
        .checkpoint
        .as_ref()
        .expect("endpoint must be promoted to checkpoint on re-window");
    assert_eq!(promoted_cp.binding.key, endpoint_binding.key);
    assert_eq!(promoted_cp.binding.options, endpoint_binding.options);
    assert_eq!(
        promoted_cp.binding.history_start,
        endpoint_binding.history_start
    );
    assert_eq!(
        promoted_cp.binding.covered_start,
        endpoint_binding.covered_start
    );
    assert_eq!(promoted_cp.binding.covered_end, endpoint_binding.covered_end);
    assert_eq!(promoted_cp.binding.forming, endpoint_binding.forming);

    // Round-trip the re-windowed frame and verify visible values match `source`.
    let bounded_data = bounded.frame().try_clone_in_budget(&mut budget).unwrap();
    let mut restored = LiveFrame::restore(bounded_data, bounded_enc.as_bytes(), &mut budget)
        .expect("re-windowed frame must round-trip");
    let s_view = source.visible_view();
    let (s_start, s_len) = (s_view.resolve_visible_row(volas_directive::live::VisRow(0)).map_or(0, |p| p.0), s_view.height());
    let r_view = restored.visible_view();
    let (r_start, r_len) = (r_view.resolve_visible_row(volas_directive::live::VisRow(0)).map_or(0, |p| p.0), r_view.height());
    assert_eq!(s_len, r_len);
    assert_eq!(
        &restored.frame().column(directive).unwrap().as_f64().unwrap()[r_start..r_start + r_len],
        &source.frame().column(directive).unwrap().as_f64().unwrap()[s_start..s_start + s_len],
    );

    // Append new rows with NaN and verify exact continuation against full execution.
    let extra = [f64::NAN, 20.0, 22.0, 24.0, 26.0];
    restored
        .append_rows(&close_f64_frame(seed.len() as i64, &extra), &mut budget)
        .unwrap();
    restored.refresh_cached(None, &mut budget).unwrap();
    assert_eq!(restored.height(), 5);

    let mut full_values = seed.to_vec();
    full_values.extend_from_slice(&extra);
    let expected_full = execute(&close_f64_frame(0, &full_values), &ast, options).unwrap();
    let v = restored.visible_view();
    let (vis_start, vis_len) = (v.resolve_visible_row(volas_directive::live::VisRow(0)).map_or(0, |p| p.0), v.height());
    assert_eq!(vis_len, 3);
    let actual_vis =
        &restored.frame().column(directive).unwrap().as_f64().unwrap()[vis_start..vis_start + vis_len];
    let expected_vis = &expected_full.as_f64().unwrap()[full_values.len() - 3..];
    for (i, (a, e)) in actual_vis.iter().zip(expected_vis).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "visible row {i}: actual={a} expected={e}");
    }
}
