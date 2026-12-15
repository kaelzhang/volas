use super::*;
use volas_core::materialization::MemoryReservation;

fn frame(values: &[Option<f64>]) -> DataFrame {
    let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
    let values = values.iter().map(|value| value.unwrap_or_default()).collect();
    DataFrame::new(vec!["close".into()], vec![Column::f64_with(values, valid).unwrap()], None).unwrap()
}

const CACHE: &str = "adaptive";

#[test]
fn wide_acceleration_bands_refresh_from_short_rings() {
    let bars = |rows| DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![Column::f64(vec![105.0; rows]), Column::f64(vec![95.0; rows]), Column::f64(vec![100.0; rows])],
        None,
    ).unwrap();
    let options = IndicatorOptions::default();
    for text in ["accbands:2147483647", "accbands.upper:2147483647", "accbands.lower:2147483647"] {
        let mut data = LiveFrame::new(bars(10)).unwrap();
        let parsed = crate::parse(text).unwrap();
        let node = crate::bind_frame(&parsed, &|name| data.frame().has_column(name)).unwrap();
        PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
        data.append_rows(&bars(1), &mut MemoryBudget::host_default())
            .unwrap();
        let mut tight = MemoryBudget::with_cap(Some((data.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap() + 16_384) as u64));
        assert!(advance_cached_in_budget(&mut data, CACHE, &node, (10, 0), None, &mut tight)
            .unwrap().is_some(), "{text}");

        // The next row needs a larger physical ring. The ordinary refresh
        // must publish an admitted successor even when the old ring declines it.
        data.append_rows(&bars(1), &mut MemoryBudget::host_default())
            .unwrap();
        let (published, refresh) = refresh_cached(&mut data, Some(CACHE), None, &mut MemoryBudget::host_default());
        refresh.unwrap();
        assert!(published, "{text}");
        let (values, after, before) = crate::exec_resume::execute_with_states(data.frame(), &node, options).unwrap();
        assert!(data.frame().column(CACHE).unwrap().equals(&values), "{text}");
        let carried = data.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
        let cache = &carried.computed[0];
        assert_eq!(cache.state.as_ref().map(|state| state.words.as_slice()), after.as_deref(), "{text}");
        assert_eq!(cache.state_before_last.as_ref().map(|state| state.words.as_slice()), before.as_deref(), "{text}");
    }
}

#[test]
fn adaptive_cache_steps_in_its_ring_without_owned_restore_capacity() {
    use volas_compute::metadata::MaStage;
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel};

    let options = IndicatorOptions::default();
    let period = 2048;
    let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(MaStage::new(period, 6).unwrap()), options).unwrap();
    assert_eq!(codec.ring_node_count().unwrap(), 1);
    let mut data = LiveFrame::new(frame(&(0..period + 2).map(|row| Some(20.0 + (row % 17) as f64)).collect::<Vec<_>>())).unwrap();
    let text = "kama:2048";
    let parsed = crate::parse(text).unwrap();
    let node = crate::bind_frame(&parsed, &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    data.append_rows(&frame(&[Some(31.0)]), &mut MemoryBudget::host_default())
        .unwrap();
    let row = data.height() - 1;
    assert!(advance_cached_in_budget(&mut data, CACHE, &node, (row, 0), None, &mut volas_core::MemoryBudget::host_default()).unwrap().is_some());

    data.append_rows(&frame(&[Some(27.0)]), &mut MemoryBudget::host_default())
        .unwrap();
    let row = data.height() - 1;
    let state = data.computed_resume_buffer(CACHE).unwrap();
    // Leave room for the candidate and borrowed scratch, below the owned restore peak.
    let bytes = state.allocated_bytes() + codec.state_words_for_prefix(usize::MAX).unwrap() as u128 * 8
        + codec.peak_state_bytes().unwrap() - period as u128 * 8;
    let mut tight = MemoryBudget::with_cap(Some((data.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap() + bytes) as u64));
    assert!(advance_cached_in_budget(&mut data, CACHE, &node, (row, 0), None, &mut tight)
        .unwrap().is_some());
    let (values, after, before) = crate::exec_resume::execute_with_states(data.frame(), &node, options).unwrap();
    assert!(data.frame().column(CACHE).unwrap().equals(&values));
    let continuation = data.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let cache = &continuation.computed[0];
    let bits = |words: &[f64]| words.iter().map(|word| word.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&cache.state.as_ref().unwrap().words), bits(&after.unwrap()));
    assert_eq!(bits(&cache.state_before_last.as_ref().unwrap().words), bits(&before.unwrap()));
}

#[test]
fn mavp_step_refuses_when_the_caller_cannot_fund_publication() {
    let bars = |rows: usize, offset| {
        let prices = Column::f64_with(
            (offset..offset + rows).map(|row| 100.0 + row as f64).collect(),
            volas_core::Validity::from_valid_iter(rows, (0..rows).map(|row| row >= rows.saturating_sub(10))).unwrap(),
        ).unwrap();
        DataFrame::new(
            vec!["close".into(), "p".into()], vec![prices, Column::f64(vec![3.0; rows])], None,
        ).unwrap()
    };
    let options = IndicatorOptions::default();
    let text = "mavp:2,8,1@close,p";
    let endpoints = |data: &LiveFrame| {
        let carried = data.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
        let cache = &carried.computed[0];
        [&cache.state, &cache.state_before_last].map(|state| {
            state.as_ref().map(|state| state.words.iter().map(|word| word.to_bits()).collect::<Vec<_>>())
        })
    };
    for row in [10, 4096] {
        let mut budget = MemoryBudget::with_cap(Some(1 << 20));
        let mut data = LiveFrame::new(bars(row, 0)).unwrap();
        let parsed = crate::parse(text).unwrap();
        let node = crate::bind_frame(&parsed, &|name| data.frame().has_column(name)).unwrap();
        PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut budget)
            .unwrap().publish_in(&mut data, &mut budget).unwrap();
        data.append_rows(&bars(1, row), &mut budget).unwrap();

        let old_values = data.frame().column(CACHE).unwrap().clone();
        let before = endpoints(&data);
        assert!(before.iter().all(Option::is_some));
        assert!(data.has_stale_computed());
        let baseline = budget.committed();
        assert!(data.reservation_bytes() > 0 && baseline >= data.reservation_bytes());
        // The long shared output can fund its copy, but has no headroom for
        // publishing endpoint proofs. The short fixture gives preparation one byte.
        let headroom = if row == 10 { 1 } else { old_values.scatter_growth_bytes(row, false).unwrap() };
        let ballast = budget.remaining() - headroom;
        let charge = MemoryReservation::try_reserve(&mut budget, 1, ballast, "fixture headroom").unwrap();
        assert_eq!(budget.remaining(), headroom);
        let committed = budget.committed();
        let prior = data.computed_resume_buffer(CACHE).unwrap();
        let resident = data.resume_state_resident(CACHE, prior, &budget);
        assert_eq!(resident, 0, "the caller already funds the endpoints");
        let span = ResumeSpan { rows: row..row + 1, since: 0, mark: None, resident, replay_only: false };
        let prepared = prepare_resume(&data, &node, prior, span, options, &mut budget);
        if row == 10 {
            assert!(matches!(&prepared, Err(VolasError::Memory(message)) if message.contains("directive continuation") || message.contains("state")), "{:?}", prepared.err());
        } else {
            let prepared = prepared.unwrap_or_else(|error| panic!("could not prepare with {headroom} bytes: {error}")).unwrap();
            assert_eq!(prepared.output.len(), 1);
            assert!(!prepared.output.has_missing());
            assert!(prepared.states.iter().all(Option::is_some));
        }
        assert_eq!(budget.committed(), committed);
        let error = advance_cached_in_budget(&mut data, CACHE, &node, (row, 0), None, &mut budget).unwrap_err();
        if row == 10 {
            assert!(matches!(&error, VolasError::Memory(_)), "{error}");
        } else {
            assert!(matches!(&error, VolasError::Memory(message) if message.contains("computed endpoint proofs")), "{error}");
        }
        assert_eq!(budget.committed(), committed);
        assert_eq!(endpoints(&data), before);
        assert_eq!(data.frame().column(CACHE).unwrap(), &old_values);
        assert!(data.has_stale_computed());
        drop(charge);
        assert_eq!(budget.committed(), baseline);
        assert!(advance_cached_in_budget(&mut data, CACHE, &node, (row, 0), None, &mut budget).unwrap().is_some());
    }
}

#[test]
fn prepare_resume_enforces_caller_budget_on_resume_cache() {
    let options = IndicatorOptions::default();
    let text = "ema:5";
    let mut data = LiveFrame::new(frame(&[Some(1.0), Some(2.0), Some(3.0), Some(4.0), Some(5.0)])).unwrap();
    let parsed = crate::parse(text).unwrap();
    let node = crate::bind_frame(&parsed, &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    data.append_rows(&frame(&[Some(6.0), Some(7.0)]), &mut MemoryBudget::host_default())
        .unwrap();
    let prior = data.computed_resume_buffer(CACHE).unwrap().clone();
    let span = ResumeSpan {
        rows: 5..7,
        since: 0,
        mark: None,
        resident: prior.allocated_bytes(),
        replay_only: false,
    };
    let mut tiny = MemoryBudget::with_cap(Some(1));
    let Err(err) = prepare_resume(&data, &node, &prior, span, options, &mut tiny) else {
        panic!("expected Memory error when caller budget is 1 byte");
    };
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
}

#[test]
fn checkpoint_for_retention_in_enforces_lead_budget() {
    let options = IndicatorOptions::default();
    let text = "ema:3";
    let mut data = LiveFrame::new(frame(&[
        Some(1.0), Some(2.0), Some(3.0), Some(4.0), Some(5.0), Some(6.0),
    ])).unwrap();
    let parsed = crate::parse(text).unwrap();
    let node = crate::bind_frame(&parsed, &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    // Slice from row 2 so the live frame retains a 2-row lead (lead_rows() > 0).
    let mut sliced = data
        .slice_rows(2, 6, &mut MemoryBudget::host_default())
        .unwrap();
    assert!(sliced.lead_rows() > 0);
    // Install a valid pending checkpoint at row 4 so checkpoint_for_retention_in hits rows_with_lead()
    // and returns directly via clone_checkpoint + retain_checkpoint without entering stage_at_in_budget.
    let pending = crate::replay::stage_checkpoint_for_retention_in(&sliced, CACHE, 4, 5, &mut MemoryBudget::host_default()).unwrap().unwrap().0;
    crate::checkpoint_fixtures::publish_pending(&mut sliced, CACHE, pending, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut tiny = MemoryBudget::with_cap(Some(1));
    let err = tiny.transient(|scope| {
        sliced.admit_current_in(scope)?;
        crate::replay::stage_checkpoint_for_retention_in(&sliced, CACHE, 4, 5, scope)
    })
        .expect_err("lead materialization in checkpoint_for_retention_in must obey caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
}

#[test]
fn checkpoint_for_retention_in_enforces_anchored_prefix_budget() {
    let options = IndicatorOptions::default();
    let period = 300;
    let text = "kama:300";
    let values: Vec<Option<f64>> = (0..period + 20).map(|i| Some(10.0 + (i % 13) as f64)).collect();
    let mut data = LiveFrame::new(frame(&values)).unwrap();
    let parsed = crate::parse(text).unwrap();
    let node = crate::bind_frame(&parsed, &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    // Wide-spacing kernel (spacing > ANCHOR_SPACING) enters replay_anchored_prefix when no anchor exists.
    let mut tiny = MemoryBudget::with_cap(Some(1));
    let err = tiny.transient(|scope| {
        data.admit_current_in(scope)?;
        crate::replay::stage_checkpoint_for_retention_in(&data, CACHE, period + 10, period + 11, scope)
    })
        .expect_err("replay_anchored_prefix must obey caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
}

#[test]
fn append_folded_in_enforces_cast_and_slice_budget() {
    let mut data = LiveFrame::new(frame(&[Some(10.0)])).unwrap();
    // Case 1: 1-row i64 matching existing f64 cell triggers convert_lossless then returns early (last_changed == false).
    let same_val_i64 = DataFrame::new(
        vec!["close".into()],
        vec![Column::i64(vec![10])],
        None,
    ).unwrap();
    let mut tiny = MemoryBudget::with_cap(Some(1));
    let err = data.append_folded(&same_val_i64, true, &mut tiny)
        .expect_err("convert_lossless in append_folded_in must obey caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
}

#[test]
fn retained_cache_in_enforces_prepend_missing_budget() {
    let options = IndicatorOptions::default();
    let text = "ma:2";
    // Earlier rows overflow sma:2 so prepare_in falls back to retained_cache_in for the retained tail.
    let retained = 2000;
    let tail = 4;
    let mut values = vec![Some(1e308); retained];
    values.extend((0..tail).map(|i| Some(10.0 + i as f64)));
    let data = LiveFrame::new(frame(&values)).unwrap();
    let parsed = crate::parse(text).unwrap();
    let node = crate::bind_frame(&parsed, &|name| data.frame().has_column(name)).unwrap();
    // Measure budget needed for just the tail slice + compute, which is much smaller than the 2004-row padded column.
    let tail_df = data.frame().slice_rows(retained, retained + tail, volas_core::SliceMode::ReadOnly).unwrap();
    let mut probe = MemoryBudget::host_default();
    let probe_ws = probe.workspace("test");
    let _ = crate::exec_resume::execute_for_live_cache_in(
        crate::operands::Frame::new(&tail_df, &probe_ws).with_options(options),
        &node,
        0,
        &mut probe,
    ).unwrap();
    let full_col_bytes = (retained + tail) as u64 * 8;
    // Cap well below the 2004-row padded column (~16 KB) yet enough for the 4-row tail slice+compute.
    let cap = (full_col_bytes / 2).max(probe.committed() as u64 + 1024);
    assert!(cap < full_col_bytes, "cap {cap} should be below full column bytes {full_col_bytes}");
    let mut tight = MemoryBudget::with_cap(Some(cap));
    let Err(err) = compute_retained_window_in(&data, &node, 0, retained, data.origin(), 0, options, &mut tight) else {
        panic!("prepend_missing in compute_retained_window_in must obey caller budget");
    };
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
}

#[test]
fn computed_publication_admits_anchors_before_installing_the_column() {
    let options = IndicatorOptions::default();
    let rows = 4096;
    let values: Vec<Option<f64>> = (0..rows).map(|i| Some(10.0 + (i % 19) as f64)).collect();
    let source = frame(&values);
    let parsed = crate::parse("ema:5").unwrap();
    let node = crate::bind_frame(&parsed, &|name| source.has_column(name)).unwrap();
    let prepare = |data: &LiveFrame| {
        PreparedCache::prepare_in(data, &node, CACHE, 0, options, &mut MemoryBudget::host_default()).unwrap()
    };
    // Price publication independently of execution. Execution's own peak can
    // exceed the directory peak and mask a missing check at publication.
    let mut lo = 0_u64;
    let mut hi = 4 * 1024 * 1024_u64;
    while lo < hi {
        let mut data = LiveFrame::new(source.clone()).unwrap();
        let mut prepared = prepare(&data);
        assert!(!prepared.anchors.is_empty());
        prepared.anchors.clear();
        let mid = lo + (hi - lo) / 2;
        if prepared.publish_in(&mut data, &mut MemoryBudget::with_cap(Some(mid))).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let mut data = LiveFrame::new(source).unwrap();
    let mut exact = MemoryBudget::with_cap(Some(lo));
    let err = prepare(&data).publish_in(&mut data, &mut exact)
        .expect_err("publishing anchor storage must obey caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
    assert!(!data.is_computed(CACHE));
    assert_eq!(exact.committed(), 0);
}

#[test]
fn prepare_resume_enforces_caller_budget_on_marked_checkpoint() {
    let options = IndicatorOptions::default();
    let mut data = LiveFrame::new(frame(&[Some(1.0), Some(2.0), Some(3.0), Some(4.0), Some(5.0)])).unwrap();
    let parsed = crate::parse("ema:5").unwrap();
    let node = crate::bind_frame(&parsed, &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    data.append_rows(
        &frame(&[Some(6.0), Some(7.0), Some(8.0)]),
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    let prior = data.computed_resume_buffer(CACHE).unwrap().clone();
    let mut without_mark = MemoryBudget::with_cap(Some(1024 * 1024));
    let span_none = ResumeSpan { rows: 5..8, since: 0, mark: None, resident: prior.allocated_bytes(),  replay_only: false };
    prepare_resume(&data, &node, &prior, span_none, options, &mut without_mark).unwrap().unwrap();
    let mut with_mark = MemoryBudget::with_cap(Some(1024 * 1024));
    let span_mark = ResumeSpan { rows: 5..8, since: 0, mark: Some(6), resident: prior.allocated_bytes(),  replay_only: false };
    let prepared = prepare_resume(&data, &node, &prior, span_mark, options, &mut with_mark).unwrap().unwrap();
    assert!(prepared.pending.as_ref().and_then(Option::as_ref).is_some());
    assert!(
        with_mark.committed() >= without_mark.committed() + crate::live::CheckpointRef::HEADER_BYTES as u128,
        "marked checkpoint must charge CheckpointRef against caller budget ({} vs {})",
        with_mark.committed(),
        without_mark.committed(),
    );
    // Sealing a marked checkpoint via checkpoint_since must reject under a 1-byte caller budget.
    let tiny = MemoryBudget::with_cap(Some(1));
    let tiny_ws = tiny.workspace("test");
    let cp_frame = crate::operands::Frame::live(&data, &tiny_ws).with_options(options);
    let words = data.copy_computed_checkpoint_words_in(CACHE, &mut volas_core::MemoryBudget::host_default()).unwrap().unwrap();
    let err = crate::exec_resume::history::checkpoint_since(
        cp_frame, &node, Some(words), 5, false, 0, None,
    ).expect_err("checkpoint_since must obey caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
}

#[test]
fn prepare_resume_chain_enforces_caller_budget_on_marked_checkpoint() {
    let options = IndicatorOptions::default();
    let mut data = LiveFrame::new(frame(&(0..12).map(|i| Some(10.0 + i as f64)).collect::<Vec<_>>())).unwrap();
    let parsed = crate::parse("ema:3@(ema:3)").unwrap();
    let node = crate::bind_frame(&parsed, &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    data.append_rows(
        &frame(&[Some(22.0), Some(23.0), Some(24.0)]),
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    let prior = data.computed_resume_buffer(CACHE).unwrap().clone();
    let mut without_mark = MemoryBudget::with_cap(Some(1024 * 1024));
    let span_none = ResumeSpan { rows: 12..15, since: 0, mark: None, resident: prior.allocated_bytes(),  replay_only: false };
    prepare_resume(&data, &node, &prior, span_none, options, &mut without_mark).unwrap().unwrap();
    let mut with_mark = MemoryBudget::with_cap(Some(1024 * 1024));
    let span_mark = ResumeSpan { rows: 12..15, since: 0, mark: Some(13), resident: prior.allocated_bytes(),  replay_only: false };
    let prepared = prepare_resume(&data, &node, &prior, span_mark, options, &mut with_mark).unwrap().unwrap();
    assert!(prepared.pending.as_ref().and_then(Option::as_ref).is_some());
    assert!(
        with_mark.committed() >= without_mark.committed() + crate::live::CheckpointRef::HEADER_BYTES as u128,
        "chain marked checkpoint must charge CheckpointRef against caller budget ({} vs {})",
        with_mark.committed(),
        without_mark.committed(),
    );
    // Also verify single-row chain resume (borrowing &snapshot without into_owned copy) produces matching output and before-last state.
    let mut single_budget = MemoryBudget::with_cap(Some(1024 * 1024));
    let span_one = ResumeSpan { rows: 12..13, since: 0, mark: None, resident: prior.allocated_bytes(),  replay_only: false };
    let single = prepare_resume(&data, &node, &prior, span_one, options, &mut single_budget).unwrap().unwrap();
    assert_eq!(single.output.len(), 1);
    assert!(single.states[0].is_some() && single.states[1].is_some());
}

#[test]
fn mavp_publish_endpoints_enforces_caller_budget() {
    let bars = |rows, offset| DataFrame::new(
        vec!["close".into(), "p".into()],
        vec![
            Column::f64((offset..offset + rows).map(|r| 100.0 + r as f64).collect()),
            Column::f64(vec![3.0; rows]),
        ],
        None,
    ).unwrap();
    let options = IndicatorOptions::default();
    let mut data = LiveFrame::new(bars(10, 0)).unwrap();
    let parsed = crate::parse("mavp:2,8,1@close,p").unwrap();
    let node = crate::bind_frame(&parsed, &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    data.append_rows(&bars(1, 10), &mut MemoryBudget::host_default())
        .unwrap();
    let prior = data.computed_resume_buffer(CACHE).unwrap().clone();
    let ws = MemoryBudget::host_default().workspace("test");
    let binding = crate::exec_resume::history::source_binding(
        crate::operands::Frame::live(&data, &ws).with_proof(&data).with_options(options),
        &node, 0, 11,
    ).unwrap();
    let resident = prior.allocated_bytes() + data.computed_resume_resident(CACHE);
    let span = ResumeSpan { rows: 10..11, since: 0, mark: None, resident,  replay_only: false };
    let mut prep_budget = MemoryBudget::host_default();
    let prepared = prepare_resume(&data, &node, &prior, span, options, &mut prep_budget).unwrap().unwrap();
    let mut tiny = MemoryBudget::with_cap(Some(1));
    let err = data.publish_computed_in(CACHE, crate::live::CachePublication::Rows {
        from: 10,
        tail: &prepared.output,
        continues: true,
        states: crate::live::CacheStates::Endpoints(publication_endpoints(prepared.states, data.height())),
        anchors: Vec::new(),
        pending: None,
        source_binding: Some(binding),
    }, &mut tiny).expect_err("CacheStates::Endpoints publication must obey caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
}

#[test]
fn apply_cell_writes_enforces_budget_on_last_write_map() {
    let rows = 2000;
    let mut data = LiveFrame::new(DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(vec![1.0; rows])],
        None,
    ).unwrap()).unwrap();
    let write = volas_core::CellWrite {
        col: 0,
        rows: (0..rows).collect(),
        values: Column::f64(vec![1.0; rows]),
    };
    let mut tiny = MemoryBudget::with_cap(Some(1));
    let err = data.apply_cell_writes(vec![write], &mut tiny)
        .expect_err("last_write map in apply_cell_writes must obey caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
}

#[test]
fn apply_cell_writes_enforces_budget_on_lead_trimming() {
    let options = IndicatorOptions::default();
    let values: Vec<Option<f64>> = (0..1200).map(|i| Some(10.0 + (i % 17) as f64)).collect();
    let mut data = LiveFrame::new(frame(&values)).unwrap();
    let long_node = crate::bind_frame(&crate::parse("ma:1000").unwrap(), &|name| data.frame().has_column(name)).unwrap();
    let short_node = crate::bind_frame(&crate::parse("ma:400").unwrap(), &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &long_node, "long", 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    PreparedCache::prepare_in(&data, &short_node, "short", 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    // Slice to the last 100 rows so lead holds 999 rows; removing "long" trims lead to 399 rows (2 * 399 < 999).
    let mut sliced = data
        .slice_rows(1100, 1200, &mut MemoryBudget::host_default())
        .unwrap();
    assert_eq!(sliced.lead_rows(), 1000);
    let long_col = sliced.frame().column_pos("long").unwrap();
    let write = volas_core::CellWrite {
        col: long_col,
        rows: vec![0],
        values: Column::f64(vec![42.0]),
    };
    // 399 trimmed f64 lead rows need 399 * 8 = 3192 bytes; 1024 bytes covers source rewrite + 1-cell write
    // but cannot cover Lead::trimmed.
    let mut tight = MemoryBudget::with_cap(Some(1024));
    let err = sliced.apply_cell_writes(vec![write], &mut tight)
        .expect_err("Lead::trimmed in apply_cell_writes must obey caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
}

#[test]
fn apply_cell_writes_enforces_budget_on_lossless_conversion() {
    let options = IndicatorOptions::default();
    let rows = 1024;
    let values: Vec<Option<f64>> = (0..rows).map(|i| Some(i as f64)).collect();
    let mut data = LiveFrame::new(frame(&values)).unwrap();
    let node = crate::bind_frame(&crate::parse("ma:2").unwrap(), &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let cache_col = data.frame().column_pos(CACHE).unwrap();
    // Keep the column uniquely owned (no clone of the buffer) so scatter_growth_bytes is 0
    // and only the lossless conversion exceeds the tight budget.
    let before_last = data.frame().columns()[cache_col].get_f64(rows - 1);
    // Converting 1024 i64 cells to f64 requires 8192 bytes, well above the 512-byte cap.
    let write = volas_core::CellWrite {
        col: cache_col,
        rows: (0..rows).collect(),
        values: Column::i64(vec![7; rows]),
    };
    let mut tight = MemoryBudget::with_cap(Some(512));
    let err = data
        .apply_cell_writes(vec![write], &mut tight)
        .expect_err("lossless conversion in apply_cell_writes must obey caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
    assert_eq!(tight.committed(), 0, "refused live cell write must not leak budget");
    assert_eq!(data.frame().columns()[cache_col].get_f64(rows - 1), before_last, "frame must stay unchanged");
}

#[test]
fn prepare_resume_chain_enforces_caller_budget_on_output_append() {
    let options = IndicatorOptions::default();
    let mut data = LiveFrame::new(frame(&(0..12).map(|i| Some(10.0 + i as f64)).collect::<Vec<_>>())).unwrap();
    let parsed = crate::parse("ema:3@(ema:3)").unwrap();
    let node = crate::bind_frame(&parsed, &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    // Append 1024 rows: chain resume splits into [12..1035] and [1035..1036], then appends the
    // final row onto the 1023-row output column (growing it to 2046 f64s = 16368 bytes).
    data.append_rows(
        &frame(&(12..1036).map(|i| Some(10.0 + i as f64)).collect::<Vec<_>>()),
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    let prior = data.computed_resume_buffer(CACHE).unwrap().clone();
    let span = || ResumeSpan { rows: 12..1036, since: 0, mark: None, resident: prior.allocated_bytes(),  replay_only: false };
    let mut measure = MemoryBudget::host_default();
    let prepared = prepare_resume(&data, &node, &prior, span(), options, &mut measure).unwrap().unwrap();
    // The held output grew from 1023 to 2046 doubles during the final append.
    assert_eq!(prepared.output.len(), 1024);
    assert_eq!(prepared.output.get_f64(1023), 1_043.0);
    // Its capacity remains charged while the prepared transaction is live.
    assert!(
        measure.committed() >= 16_368,
        "chain prepare_resume must charge output growth (>= 16368B) to caller budget, got {}",
        measure.committed(),
    );
    let mut tight = MemoryBudget::with_cap(Some(measure.committed().saturating_sub(1) as u64));
    let Err(err) = prepare_resume(&data, &node, &prior, span(), options, &mut tight) else {
        panic!("tight budget must refuse chain output append");
    };
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
    assert_eq!(tight.committed(), 0, "refused prepare_resume must not leak budget");
    drop(prepared);
    assert_eq!(measure.committed(), 0);
}

#[test]
fn publish_computed_in_install_enforces_budget_on_lead_trimming() {
    let options = IndicatorOptions::default();
    let values: Vec<Option<f64>> = (0..1200).map(|i| Some(10.0 + (i % 17) as f64)).collect();
    let mut data = LiveFrame::new(frame(&values)).unwrap();
    let long_node = crate::bind_frame(&crate::parse("ma:1000").unwrap(), &|name| data.frame().has_column(name)).unwrap();
    let short_node = crate::bind_frame(&crate::parse("ma:400").unwrap(), &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &long_node, "long", 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    PreparedCache::prepare_in(&data, &short_node, "short", 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    // Slice to the last 100 rows so lead holds 1000 rows; reinstalling "long" triggers Lead::trimmed to 400 rows.
    let mut sliced = data
        .slice_rows(1100, 1200, &mut MemoryBudget::host_default())
        .unwrap();
    assert_eq!(sliced.lead_rows(), 1000);
    let col = sliced.frame().column("long").unwrap().clone();
    let binding_key: std::sync::Arc<str> = std::sync::Arc::from(sliced.computed_binding_key("long").unwrap());
    let reach = crate::lookback::reach(&long_node);
    let ws = MemoryBudget::host_default().workspace("test");
    let binding = crate::exec_resume::history::source_binding(
        crate::operands::Frame::live(&sliced, &ws).with_proof(&sliced).with_options(options),
        &long_node,
        sliced.origin(),
        sliced.height(),
    ).unwrap();
    // 400 trimmed f64 lead rows need 3200 bytes; 1024 bytes covers empty proofs/anchors but not Lead::trimmed.
    let mut tight = MemoryBudget::with_cap(Some(1024));
    let err = sliced.publish_computed_in("long", crate::live::CachePublication::Install {
        values: col,
        directive: long_node.clone(),
        reach,
        states: [None, None],
        anchors: Vec::new(),
        options,
        binding_key,
        source_binding: Some(binding),
    }, &mut tight).expect_err("Lead::trimmed in publish_computed_in(Install) must obey caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
    assert_eq!(tight.committed(), 0, "refused install must not leak budget");
}

#[test]
fn publish_computed_in_install_rolls_back_anchor_budget_on_rejection() {
    let options = IndicatorOptions::default();
    let values: Vec<Option<f64>> = (0..600).map(|i| Some(10.0 + (i % 19) as f64)).collect();
    let mut data = LiveFrame::new(frame(&values)).unwrap();
    let node = crate::bind_frame(&crate::parse("ema:5").unwrap(), &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let anchor = data.computed_anchors_ref(CACHE).unwrap().nearest(511).unwrap().into_owned_in(&mut MemoryBudget::host_default()).unwrap();
    let col = data.frame().column(CACHE).unwrap().clone();
    let binding_key: std::sync::Arc<str> = std::sync::Arc::from(data.computed_binding_key(CACHE).unwrap());
    let reach = crate::lookback::reach(&node);
    let ws = MemoryBudget::host_default().workspace("test");
    let binding = crate::exec_resume::history::source_binding(
        crate::operands::Frame::live(&data, &ws).with_proof(&data).with_options(options),
        &node,
        0,
        data.height(),
    ).unwrap();
    // Installing into raw column "close" passes anchor admission then fails column_replacement_start.
    let mut budget = MemoryBudget::with_cap(Some(1024 * 1024));
    let err = data.publish_computed_in("close", crate::live::CachePublication::Install {
        values: col,
        directive: node.clone(),
        reach,
        states: [None, None],
        anchors: vec![anchor],
        options,
        binding_key,
        source_binding: Some(binding),
    }, &mut budget).expect_err("installing computed cache over raw column must be rejected");
    assert!(matches!(err, VolasError::Value(_)), "expected Value error, got {err}");
    assert_eq!(budget.committed(), 0, "rejected install must roll back anchor budget");
}

#[test]
fn publish_computed_in_rows_enforces_budget_on_non_replay_anchors() {
    let options = IndicatorOptions::default();
    let values: Vec<Option<f64>> = (0..600).map(|i| Some(10.0 + (i % 19) as f64)).collect();
    let mut data = LiveFrame::new(frame(&values)).unwrap();
    let node = crate::bind_frame(&crate::parse("ema:5").unwrap(), &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let anchor = data.computed_anchors_ref(CACHE).unwrap().nearest(511).unwrap().into_owned_in(&mut MemoryBudget::host_default()).unwrap();
    let tail = Column::f64(vec![data.frame().column(CACHE).unwrap().get_f64(599)]);
    let ws = MemoryBudget::host_default().workspace("test");
    let binding = crate::exec_resume::history::source_binding(
        crate::operands::Frame::live(&data, &ws).with_proof(&data).with_options(options),
        &node,
        0,
        data.height(),
    ).unwrap();
    // Cap covers tail bytes + 1 byte, far below the anchor allocation.
    let mut tight = MemoryBudget::with_cap(Some(tail.allocated_bytes() as u64 + 1));
    let err = data.publish_computed_in(CACHE, crate::live::CachePublication::Rows {
        from: 599,
        tail: &tail,
        continues: true,
        states: crate::live::CacheStates::Unchanged,
        anchors: vec![anchor],
        pending: None,
        source_binding: Some(binding),
    }, &mut tight).expect_err("non-Replay anchor publication in publish_computed_in(Rows) must obey caller budget");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
}

#[test]
fn compact_to_rolls_back_continued_column_budget_on_failure() {
    let options = IndicatorOptions::default();
    // 500 rows (< ANCHOR_SPACING=512): compact_to(400) has head=100, at=99 so
    // checkpoint_for_retention_in produces 0 anchors and returns Ok(Some(cp));
    // prepare_continued_columns then commits CheckpointRef::admit_owned before mat.admit fails.
    let rows = 500;
    let df = DataFrame::new(
        vec!["close".into(), "x1".into(), "x2".into(), "x3".into()],
        vec![
            Column::f64((0..rows).map(|i| 10.0 + (i % 19) as f64).collect()),
            Column::f64(vec![1.0; rows]),
            Column::f64(vec![2.0; rows]),
            Column::f64(vec![3.0; rows]),
        ],
        None,
    ).unwrap();
    let mut data = LiveFrame::new(df).unwrap();
    let node = crate::bind_frame(&crate::parse("ema:5").unwrap(), &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut lo = 0_u64;
    let mut hi = 4 * 1024 * 1024_u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut probe = data.try_clone(&mut MemoryBudget::host_default()).unwrap();
        let mut b = MemoryBudget::with_cap(Some(mid));
        if probe.compact_to(400, &mut b).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    assert!(lo > 0);
    // Keep a clone alive so column sharing matches the binary-search probe.
    let _pin = data.try_clone(&mut MemoryBudget::host_default()).unwrap();
    let mut tight = MemoryBudget::with_cap(Some(lo - 1));
    let err = data.compact_to(400, &mut tight)
        .expect_err("tight budget must refuse compact_to");
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
    assert_eq!(tight.committed(), 0, "refused compact_to must not leak prepare_continued_columns budget");
}

#[test]
fn slice_rows_in_budget_rolls_back_continued_column_budget_on_failure() {
    let options = IndicatorOptions::default();
    // 800 rows with a Closed pending checkpoint at row 699 (covered.end = 700):
    // slice_rows_in_budget(0, 700) rebinds pending phase from Closed to Forming via
    // CheckpointRef::admit_owned inside prepare_continued_columns before the float slab fails.
    let rows = 800;
    let df = DataFrame::new(
        vec!["close".into(), "x1".into(), "x2".into(), "x3".into()],
        vec![
            Column::f64((0..rows).map(|i| 10.0 + (i % 19) as f64).collect()),
            Column::f64(vec![1.0; rows]),
            Column::f64(vec![2.0; rows]),
            Column::f64(vec![3.0; rows]),
        ],
        None,
    ).unwrap();
    let mut data = LiveFrame::new(df).unwrap();
    let node = crate::bind_frame(&crate::parse("ema:5").unwrap(), &|name| data.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let pending = crate::replay::stage_checkpoint_for_retention_in(&data, CACHE, 699, 700, &mut MemoryBudget::host_default()).unwrap().unwrap().0;
    crate::checkpoint_fixtures::publish_pending(&mut data, CACHE, pending, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let mut lo = 0_u64;
    let mut hi = 4 * 1024 * 1024_u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut b = MemoryBudget::with_cap(Some(mid));
        if data.slice_rows(0, 700, &mut b).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    assert!(lo > 0);
    let mut tight = MemoryBudget::with_cap(Some(lo - 1));
    let Err(err) = data.slice_rows(0, 700, &mut tight) else {
        panic!("tight budget must refuse slice_rows_in_budget");
    };
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err}");
    assert_eq!(tight.committed(), 0, "refused slice_rows_in_budget must not leak prepare_continued_columns budget");
}

#[test]
fn checkpoint_for_retention_in_charges_persisted_anchors_to_budget() {
    let options = IndicatorOptions::default();
    let values: Vec<Option<f64>> = (0..1200).map(|i| Some(10.0 + (i % 19) as f64)).collect();
    let mut data = LiveFrame::new(frame(&values)).unwrap();
    let node = crate::bind_frame(&crate::parse("ema:5").unwrap(), &|name| data.frame().has_column(name)).unwrap();
    let prepared = PreparedCache::prepare_in(&data, &node, CACHE, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap();
    // Install without pre-populated anchors so checkpoint_for_retention_in replays and persists anchors.
    let ws = MemoryBudget::host_default().workspace("test");
    let binding = crate::exec_resume::history::source_binding(
        crate::operands::Frame::live(&data, &ws).with_proof(&data).with_options(options),
        &node,
        0,
        data.height(),
    ).unwrap();
    let reach = crate::lookback::reach(&node);
    let col = crate::exec::execute(data.frame(), &node, options).unwrap();
    let binding_key = std::sync::Arc::clone(&prepared.binding_key);
    data.publish_computed_in(CACHE, crate::live::CachePublication::Install {
        values: col,
        directive: node.clone(),
        reach,
        states: [None, None],
        anchors: Vec::new(),
        options,
        binding_key,
        source_binding: Some(binding),
    }, &mut MemoryBudget::host_default()).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(4 * 1024 * 1024));
    let (cp, anchors) =
        crate::replay::stage_checkpoint_for_retention_in(&data, CACHE, 1100, 1101, &mut budget)
            .unwrap().unwrap();
    data.keep_computed_anchors_in(CACHE, anchors, &mut budget).unwrap();
    assert!(cp.at <= 1100);
    assert!(
        budget.committed() > 0,
        "checkpoint_for_retention_in must charge persisted anchors to caller budget, got 0",
    );
}

#[test]
fn refresh_cached_in_enforces_caller_budget_on_single_row_advance() {
    let options = IndicatorOptions::default();
    let values: Vec<Option<f64>> = (0..32).map(|i| Some(10.0 + (i % 13) as f64)).collect();
    for expr in ["ema:5", "ema:3@(ma:5)", "stddev:5"] {
        let mut data = LiveFrame::new(frame(&values)).unwrap();
        let node = crate::bind_frame(&crate::parse(expr).unwrap(), &|name| data.frame().has_column(name)).unwrap();
        PreparedCache::prepare_in(&data, &node, expr, 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut data, &mut volas_core::MemoryBudget::host_default()).unwrap();
        data.append_rows(&frame(&[Some(25.0)]), &mut MemoryBudget::host_default())
            .unwrap();
        assert!(data.has_stale_computed(), "{expr}");

        let mut tight = MemoryBudget::with_cap(Some(1));
        let (published, res) = refresh_cached(&mut data, Some(expr), None, &mut tight);
        assert!(!published, "{expr}: tight budget must not publish");
        assert!(matches!(res, Err(VolasError::Memory(_))), "{expr}: expected Memory error, got {res:?}");
        assert_eq!(tight.committed(), 0, "{expr}: failed single-row advance must not leak budget");
        assert!(data.has_stale_computed(), "{expr}: frame must remain cleanly stale after rejection");

        let mut ample = MemoryBudget::with_cap(Some(1024 * 1024));
        let (published, res) = refresh_cached(&mut data, Some(expr), None, &mut ample);
        assert!(published, "{expr}: ample budget must publish");
        res.unwrap_or_else(|e| panic!("{expr} failed under ample budget: {e}"));
        assert!(!data.has_stale_computed(), "{expr}");
    }
}

#[test]
fn concurrent_wide_word_scratch_does_not_starve_other_thread_advance() {
    use std::sync::{Arc, Barrier};

    let options = IndicatorOptions::default();
    let values: Vec<Option<f64>> = (0..128).map(|i| Some(100.0 + (i % 17) as f64)).collect();

    // Thread A holds a >64-word heap WordScratch open inside advance_computed_in.
    let mut wide = LiveFrame::new(frame(&values)).unwrap();
    let wide_node = crate::bind_frame(&crate::parse("ema:5").unwrap(), &|n| wide.frame().has_column(n)).unwrap();
    let big_state = vec![1.0_f64; 512];
    let binding_key: Arc<str> = Arc::from("wide");
    let source_binding = Some(wide.checkpoint_binding(Arc::clone(&binding_key), options, 0, wide.height()).unwrap());
    wide.publish_computed_in("wide", crate::live::CachePublication::Install {
        values: Column::f64(vec![1.0; wide.height()]),
        directive: wide_node,
        reach: crate::live::Reach { lookback: 0, resume: 0, continuation: 0, history: crate::live::History::Recursive },
        states: crate::live::StateBuffer::word_pair_in_budget(
            [Some(big_state), None], 0, &mut MemoryBudget::host_default(),
        ).unwrap(),
        anchors: Vec::new(),
        options,
        binding_key,
        source_binding,
    }, &mut MemoryBudget::host_default()).unwrap();
    wide.append_rows(&frame(&[Some(150.0)]), &mut MemoryBudget::host_default())
        .unwrap();

    // Thread B advances an independent LiveFrame with a tight budget that fits only B's own work.
    let mut small = LiveFrame::new(frame(&values[..16])).unwrap();
    let small_node = crate::bind_frame(&crate::parse("ema:5").unwrap(), &|n| small.frame().has_column(n)).unwrap();
    PreparedCache::prepare_in(&small, &small_node, "ema:5", 0, options, &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut small, &mut volas_core::MemoryBudget::host_default()).unwrap();
    small
        .append_rows(&frame(&[Some(200.0)]), &mut MemoryBudget::host_default())
        .unwrap();

    // Measure B's exact minimum cap alone.
    let mut lo = 0_u64;
    let mut hi = 65536_u64;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut probe = small.try_clone(&mut MemoryBudget::host_default()).unwrap();
        let mut b = MemoryBudget::with_cap(Some(mid));
        if refresh_cached(&mut probe, Some("ema:5"), None, &mut b).1.is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let exact_b_cap = lo;

    let entered = Arc::new(Barrier::new(2));
    let done = Arc::new(Barrier::new(2));
    let entered_a = Arc::clone(&entered);
    let done_a = Arc::clone(&done);

    let handle_a = std::thread::spawn(move || {
        let stepped = wide.advance_computed_in("wide", &mut volas_core::MemoryBudget::host_default(), |f, session| {
            let _ = session.step_words(f, |_, words, _, next| {
                next.copy_from_slice(words);
                entered_a.wait();
                done_a.wait();
                Ok(Some(volas_core::Scalar::F64(1.0)))
            })?;
            Ok(())
        }).unwrap();
        assert!(stepped.is_some());
    });

    entered.wait();
    let mut budget_b = MemoryBudget::with_cap(Some(exact_b_cap));
    let (published, res) = refresh_cached(&mut small, Some("ema:5"), None, &mut budget_b);
    done.wait();
    handle_a.join().unwrap();

    assert!(published, "thread B must publish without interference from thread A's heap scratch");
    res.expect("thread B must succeed at its exact cap while thread A holds a large WordScratch");
}

#[test]
fn a_chain_reuses_its_funded_endpoints_when_refreshing_a_tail() {
    use volas_core::materialization::MemoryReservation;

    let mut budget = MemoryBudget::with_cap(Some(128 * 1024));
    let rows = |from, to| frame(&(from..to).map(|row| Some(f64::from(row) + 10.0)).collect::<Vec<_>>());
    // The append must fit both physical row buffers before the tail allowance
    // is tightened. Three rows cross each buffer's growth boundary.
    let end = 2_400;
    let mut live = LiveFrame::new(rows(0, end)).unwrap();
    let node = crate::live::bind_live_frame(&live, &crate::parse("ema:3@(ema:3)").unwrap()).unwrap();
    live.install_computed(CACHE, node, Default::default(), &mut budget).unwrap();
    live.append_rows(&rows(end, end + 3), &mut budget).unwrap();
    let committed = budget.committed();
    assert!(committed >= (2 * 4_096 * size_of::<f64>()) as u128);
    let allowance = 4_096;
    let ballast = MemoryReservation::try_reserve(
        &mut budget, 1, 128 * 1024 - committed - allowance, "test ballast",
    ).unwrap();
    assert_eq!(budget.remaining(), allowance);
    let prior = live.computed_resume_buffer(CACHE).unwrap();
    let resident = live.resume_state_resident(CACHE, prior, &budget);
    assert_eq!(resident, 0, "the current budget owns both held endpoints");
    let node = live.computed_directive(CACHE).unwrap();
    let span = ResumeSpan { rows: end as usize..end as usize + 3, since: 0, mark: None, resident, replay_only: false };
    let prepared = prepare_resume(&live, node, prior, span, Default::default(), &mut budget).unwrap().unwrap();
    // Each EMA(3) lags a unit-step arithmetic progression by one.
    assert_eq!(prepared.output.null_count(), 0);
    assert_eq!(prepared.output.as_f64().unwrap(), &[2_408.0, 2_409.0, 2_410.0]);
    drop(prepared);
    assert_eq!(budget.committed(), committed + ballast.bytes());
    drop(ballast);

    live.refresh_cached(Some(CACHE), &mut budget).unwrap();
    let out = live.frame().column(CACHE).unwrap();
    assert_eq!(out.null_count(), 4);
    assert_eq!(&out.as_f64().unwrap()[end as usize..], &[2_408.0, 2_409.0, 2_410.0]);
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
}
