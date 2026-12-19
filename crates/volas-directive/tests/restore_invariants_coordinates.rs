//! Decoder-boundary tests for `LiveFrame::restore` coordinates, bounds, and
//! observation-position invariants.
//!
//! Every negative test builds a `VOLASCT1` record with a valid envelope and
//! checksum that violates exactly one coordinate or bound invariant.

mod support;
#[path = "support/volasct1.rs"]
mod volasct1;

use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, Validity, VolasError};
use volas_directive::{parse, ContinuationError, LiveFrame, RowSelection, ServiceError};
use volasct1::{
    encode_column, CheckpointBindingRecord, CheckpointPayloadRecord, CheckpointRecord,
    Volasct1Record,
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
        Ok(_) => panic!("expected LiveFrame::restore to refuse invalid record"),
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
fn origin_overflow_and_float_limit_for_cached_directives_are_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let prices: Vec<f64> = (1..=10).map(f64::from).collect();
    let mut live = LiveFrame::new_in_budget(close_frame(0, &prices), &mut budget).unwrap();
    live.install_computed(
        "ema:20",
        (*parse("ema:20").unwrap()).clone(),
        Default::default(),
        &mut budget,
    )
    .unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let encoded = live.encode_continuation(&mut budget).unwrap();
    let base = Volasct1Record::decode(encoded.as_bytes());

    // Origins near u64::MAX - 10 and (1 << 53) - 9 with 10 rows exceed the carried-state limit.
    for bad_origin in [u64::MAX - 10, (1_u64 << 53) - 9, u64::MAX] {
        let mut rec = base.clone();
        rec.coords.origin = bad_origin;
        rec.coords.lead_rows = 0;
        rec.lead.clear();
        rec.computed[0].since = bad_origin;
        rec.computed[0].valid_rows = 5;
        rec.computed[0].first_present = None;
        rec.computed[0].state = None;
        rec.computed[0].state_before_last = None;
        rec.computed[0].checkpoint = None;
        if let Some(end) = bad_origin.checked_add(10) {
            rec.cover_source_history(bad_origin, end);
        }
        assert_restore_refused_budget_neutral(&data, &rec.encode(), &mut budget, |err| {
            assert!(
                matches!(err, ServiceError::Continuation(ContinuationError::Malformed)),
                "expected Malformed for origin={bad_origin}, got {err:?}"
            );
        });
    }

    // Data-only frame with origin = usize::MAX and 2 rows has unrepresentable end.
    let data_only_live = LiveFrame::new_in_budget(close_frame(0, &[1.0, 2.0]), &mut budget).unwrap();
    let data_only = data_only_live.frame().try_clone_in_budget(&mut budget).unwrap();
    let enc_plain = data_only_live.encode_continuation(&mut budget).unwrap();
    let mut plain_rec = Volasct1Record::decode(enc_plain.as_bytes());
    plain_rec.coords.origin = u64::MAX;
    assert_restore_refused_budget_neutral(&data_only, &plain_rec.encode(), &mut budget, |err| {
        assert!(
            matches!(err, ServiceError::Continuation(ContinuationError::Malformed)),
            "expected Malformed for data-only origin=u64::MAX, got {err:?}"
        );
    });
}

#[test]
fn data_only_origin_past_float_limit_roundtrips_exactly() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let start: u64 = (1_u64 << 53) + 1;
    let live = LiveFrame::new_in_budget(close_frame(start as i64, &[10.0, 20.0]), &mut budget).unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let enc = live.encode_continuation(&mut budget).unwrap();
    let mut rec = Volasct1Record::decode(enc.as_bytes());
    rec.coords.origin = start;
    rec.cover_source_history(start, start + 2);

    let restored = LiveFrame::restore(data, &rec.encode(), &mut budget)
        .expect("data-only origin past 2^53 must be accepted");
    assert_eq!(restored.origin(), start as usize);
    let reencoded = restored.encode_continuation(&mut budget).unwrap();
    let decoded = Volasct1Record::decode(reencoded.as_bytes());
    assert_eq!(decoded.coords.origin, start);
}

#[test]
fn origin_zero_with_lead_before_source_history_is_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let prices: Vec<f64> = (1..=10).map(f64::from).collect();
    let mut live = LiveFrame::new_in_budget(close_frame(0, &prices), &mut budget).unwrap();
    live.install_computed(
        "wma:5",
        (*parse("wma:5").unwrap()).clone(),
        Default::default(),
        &mut budget,
    )
    .unwrap();
    let sliced = live.select_rows(RowSelection::Contiguous(4..10), &mut budget).unwrap();
    let data = sliced.frame().try_clone_in_budget(&mut budget).unwrap();
    let enc = sliced.encode_continuation(&mut budget).unwrap();
    let mut rec = Volasct1Record::decode(enc.as_bytes());
    assert!(rec.coords.lead_rows > 0 && rec.coords.origin == 4);

    // Mutate origin to 0 while lead_rows > 0 (lead starts before source history).
    rec.coords.origin = 0;
    assert_restore_refused_budget_neutral(&data, &rec.encode(), &mut budget, |err| {
        assert!(
            matches!(err, ServiceError::Continuation(ContinuationError::Malformed)),
            "expected Malformed for origin=0 with lead_rows>0, got {err:?}"
        );
    });
}

#[test]
fn valid_rows_exceeding_height_or_usize_max_is_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let prices = vec![3.0_f64; 2_000];
    let mut live = LiveFrame::new_in_budget(close_frame(0, &prices), &mut budget).unwrap();
    live.install_computed(
        "ema:2",
        (*parse("ema:2").unwrap()).clone(),
        Default::default(),
        &mut budget,
    )
    .unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let enc = live.encode_continuation(&mut budget).unwrap();
    let base = Volasct1Record::decode(enc.as_bytes());

    for bad_valid_rows in [2_001_u64, u64::MAX] {
        let mut rec = base.clone();
        rec.computed[0].valid_rows = bad_valid_rows;
        rec.computed[0].state = None;
        rec.computed[0].state_before_last = None;
        assert_restore_refused_budget_neutral(&data, &rec.encode(), &mut budget, |err| {
            assert!(
                matches!(
                    err,
                    ServiceError::Continuation(ContinuationError::History { column })
                    if column == "ema:2"
                ),
                "expected History(ema:2) for valid_rows={bad_valid_rows}, got {err:?}"
            );
        });
    }
}

#[test]
fn checkpoint_covered_bounds_overflow_empty_and_exact_boundaries() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let series: Vec<f64> = (1..=60).map(f64::from).collect();
    let mut whole = LiveFrame::new_in_budget(close_frame(0, &series), &mut budget).unwrap();
    whole
        .install_computed(
            "ema:5",
            (*parse("ema:5").unwrap()).clone(),
            Default::default(),
            &mut budget,
        )
        .unwrap();
    let whole_rec = Volasct1Record::decode(whole.encode_continuation(&mut budget).unwrap().as_bytes());
    let base_binding = whole_rec.computed[0]
        .state
        .as_ref()
        .expect("whole state")
        .binding
        .clone();

    let sliced = whole
        .select_rows(RowSelection::Contiguous(40..43), &mut budget)
        .unwrap();
    let data = sliced.frame().try_clone_in_budget(&mut budget).unwrap();
    let slice_rec = Volasct1Record::decode(sliced.encode_continuation(&mut budget).unwrap().as_bytes());
    let origin = slice_rec.coords.origin; // 40
    let end = origin + 3; // 43
    let since = origin - 1; // 39

    let make_raw_cp = |start: u64, stop: u64, budget: &mut MemoryBudget| -> CheckpointRecord {
        let mut binding: CheckpointBindingRecord = base_binding.clone();
        binding.history_start = start;
        binding.covered_start = start;
        binding.covered_end = stop;
        binding.forming = stop == end;
        let len = stop.saturating_sub(start).min(end.saturating_sub(start)) as usize;
        let slice_start = (start as usize).min(series.len());
        let slice_end = (slice_start + len).min(series.len());
        let col = Column::f64(series[slice_start..slice_end].to_vec());
        CheckpointRecord {
            binding,
            payload: CheckpointPayloadRecord::Raw(vec![(
                "close".into(),
                encode_column(&col, budget),
            )]),
        }
    };

    // Out-of-bounds / empty / overflow covered intervals must be refused.
    let bad_cases: [(&str, u64, u64, u64); 4] = [
        ("covered end u64::MAX", 0, 0, u64::MAX),
        ("covered past frame end", 0, 0, end + 1),
        ("covered before since", since, since, since),
        ("empty covered (0, 0)", 0, 0, 0),
    ];
    for (label, entry_since, start, stop) in bad_cases {
        let mut rec = slice_rec.clone();
        rec.computed[0].since = entry_since;
        rec.computed[0].first_present = None;
        rec.computed[0].state = None;
        rec.computed[0].state_before_last = None;
        rec.computed[0].checkpoint = Some(make_raw_cp(start, stop, &mut budget));
        assert_restore_refused_budget_neutral(&data, &rec.encode(), &mut budget, |err| {
            assert!(
                matches!(
                    err,
                    ServiceError::Continuation(ContinuationError::History { column })
                    if column == "ema:5"
                ),
                "case {label}: expected History(ema:5), got {err:?}"
            );
        });
    }

    // Positive exact-boundary acceptance at at = end - 1 (stop = end) and at = since (stop = since + 1).
    for stop in [end, since + 1] {
        let mut rec = slice_rec.clone();
        rec.computed[0].since = since;
        rec.computed[0].first_present = Some(since);
        rec.computed[0].state = None;
        rec.computed[0].state_before_last = None;
        rec.computed[0].checkpoint = Some(make_raw_cp(since, stop, &mut budget));
        let restored = LiveFrame::restore(data.clone(), &rec.encode(), &mut budget)
            .unwrap_or_else(|e| panic!("expected boundary stop={stop} to succeed, got {e:?}"));
        assert!(restored.is_computed("ema:5"));
    }
}

#[test]
fn first_present_outside_history_and_rows_is_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let prices: Vec<f64> = (1..=30).map(f64::from).collect();
    let mut live = LiveFrame::new_in_budget(close_frame(0, &prices), &mut budget).unwrap();
    live.install_computed(
        "ema:5",
        (*parse("ema:5").unwrap()).clone(),
        Default::default(),
        &mut budget,
    )
    .unwrap();
    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let enc = live.encode_continuation(&mut budget).unwrap();
    let base = Volasct1Record::decode(enc.as_bytes());

    for bad_first in [30_u64, 1_000_000] {
        let mut rec = base.clone();
        rec.computed[0].first_present = Some(bad_first);
        assert_restore_refused_budget_neutral(&data, &rec.encode(), &mut budget, |err| {
            assert!(
                matches!(
                    err,
                    ServiceError::Continuation(ContinuationError::History { column })
                    if column == "ema:5"
                ),
                "expected History(ema:5) for first_present={bad_first}, got {err:?}"
            );
        });
    }

    // Also test first_present < since on a shifted slice.
    let sliced = live
        .select_rows(RowSelection::Contiguous(10..20), &mut budget)
        .unwrap();
    let slice_data = sliced.frame().try_clone_in_budget(&mut budget).unwrap();
    let mut slice_rec =
        Volasct1Record::decode(sliced.encode_continuation(&mut budget).unwrap().as_bytes());
    slice_rec.computed[0].since = 10;
    slice_rec.computed[0].first_present = Some(5);
    slice_rec.computed[0].state = None;
    slice_rec.computed[0].state_before_last = None;
    slice_rec.computed[0].checkpoint = None;
    assert_restore_refused_budget_neutral(&slice_data, &slice_rec.encode(), &mut budget, |err| {
        assert!(
            matches!(
                err,
                ServiceError::Continuation(ContinuationError::History { column })
                if column == "ema:5"
            ),
            "expected History(ema:5) for first_present < since, got {err:?}"
        );
    });
}

#[test]
fn packed_observation_coordinate_outside_checkpoint_span_is_refused() {
    let (_budget_handle, mut budget) = support::tracked_budget();
    let name = "ma:4";
    let init = DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![1.0, 2.0, 3.0, 10.0])],
        None,
    )
    .unwrap();
    let mut live =
        LiveFrame::bounded(init, 1, &[name], Default::default(), &mut budget).unwrap();
    for step in 0..15 {
        let col = if step < 14 {
            Column::from_f64_buffer(
                vec![0.0].into(),
                Validity::from_valid_iter(1, [false]).unwrap(),
            )
            .unwrap()
        } else {
            Column::f64(vec![12.0])
        };
        let row = DataFrame::new(vec!["close".into()], vec![col], None).unwrap();
        live.append_rows(&row, &mut budget).unwrap();
        live.refresh_cached(Some(name), &mut budget).unwrap();
    }

    let data = live.frame().try_clone_in_budget(&mut budget).unwrap();
    let enc = live.encode_continuation(&mut budget).unwrap();
    let base = Volasct1Record::decode(enc.as_bytes());

    // Sanity check: unmodified record restores and computes exact median.
    let restored = LiveFrame::restore(data.clone(), enc.as_bytes(), &mut budget).unwrap();
    assert_eq!(restored.frame().column(name).unwrap().len(), live.height());

    // Mutate the last observation position inside the checkpoint's VOLASIS1 word stream
    // to equal covered.end (out of span).
    let mut rec = base.clone();
    let cp = rec.computed[0]
        .checkpoint
        .as_mut()
        .expect("packed median checkpoint");
    let covered_end = cp.binding.covered_end;
    let CheckpointPayloadRecord::State { state_bytes, .. } = &mut cp.payload else {
        panic!("expected stateful packed observation checkpoint");
    };
    // Single CarriedState: [0u8, payload_len: u64, VOLASIS1...]
    assert_eq!(state_bytes[0], 0);
    let payload_len = u64::from_le_bytes(state_bytes[1..9].try_into().unwrap()) as usize;
    let payload = &mut state_bytes[9..9 + payload_len];
    assert_eq!(&payload[..8], b"VOLASIS1");
    let word_count = u64::from_le_bytes(payload[8..16].try_into().unwrap()) as usize;
    let words_offset = payload.len() - word_count * 8;
    // Locate a position word matching 3.0 (the last observation in [1, 2, 3]) and push it to covered_end.
    let mut replaced = false;
    for i in (0..word_count).rev() {
        let off = words_offset + i * 8;
        let w = f64::from_bits(u64::from_le_bytes(payload[off..off + 8].try_into().unwrap()));
        if (w - 3.0).abs() == 0.0 {
            let out_of_span = covered_end as f64;
            payload[off..off + 8].copy_from_slice(&out_of_span.to_bits().to_le_bytes());
            replaced = true;
            break;
        }
    }
    assert!(replaced, "expected to locate packed observation position 3.0");

    assert_restore_refused_budget_neutral(&data, &rec.encode(), &mut budget, |err| {
        assert!(
            matches!(
                err,
                ServiceError::Continuation(ContinuationError::History { column })
                if column == name
            ),
            "expected History({name}) for out-of-span packed observation position, got {err:?}"
        );
    });
}

#[test]
fn unheld_huge_lead_rows_under_tight_budget_is_refused() {
    // From test_pickle_lead_budget.py: unheld lead_rows = (1 << 53) - 10 with empty lead
    // on a 1-row frame under a tight 1 MiB budget cap must be refused (memory or malformed)
    // rather than accepted with an unbounded virtual lead.
    let mut setup_budget = MemoryBudget::unbounded();
    let mut live = LiveFrame::new_in_budget(close_frame(0, &[1.0]), &mut setup_budget).unwrap();
    live.install_computed(
        "ema:5",
        (*parse("ema:5").unwrap()).clone(),
        Default::default(),
        &mut setup_budget,
    )
    .unwrap();
    let data = live.frame().try_clone_in_budget(&mut setup_budget).unwrap();
    let enc = live.encode_continuation(&mut setup_budget).unwrap();
    let mut rec = Volasct1Record::decode(enc.as_bytes());
    let huge: u64 = (1_u64 << 53) - 10;
    rec.coords.origin = huge;
    rec.coords.lead_rows = huge;
    rec.lead.clear();
    rec.cover_source_history(0, huge + 1);
    rec.computed[0].valid_rows = 0;
    rec.computed[0].since = 0;
    rec.computed[0].first_present = None;
    rec.computed[0].state = None;
    rec.computed[0].state_before_last = None;
    rec.computed[0].checkpoint = None;
    rec.computed[0].lost = None;

    let tight_handle = volas_core::BudgetLedgerHandle::with_cap(1 << 20);
    let mut tight = tight_handle.open_budget();
    let committed = tight_handle.committed();
    let res = LiveFrame::restore(data, &rec.encode(), &mut tight);
    match res {
        Err(ServiceError::Core(VolasError::Memory(_)) | ServiceError::Continuation(_)) => {}
        Err(other) => panic!("expected MemoryError or Continuation refusal, got {other:?}"),
        Ok(_) => panic!("expected MemoryError or Continuation refusal for huge unheld lead_rows, got Ok"),
    }
    assert_eq!(tight_handle.committed(), committed);
}
