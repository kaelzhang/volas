use super::*;

const TAG_BYTES: usize = 137;
// A candidate holds one typed value per data column. The largest payload
// has Scalar's layout, with a separate discriminant for the fold value.
const CANDIDATE_CELL: std::alloc::Layout =
    std::alloc::Layout::new::<(volas_core::Scalar, usize)>();

fn bar(timestamp: i64, volume: f64, tag: &str) -> DataFrame {
    DataFrame::new(
        ["volume", "tag", "open", "high", "low"].map(str::to_owned).into(),
        vec![Column::f64(vec![volume]), Column::str(vec![tag.into()]),
            Column::f64(vec![4.]), Column::f64(vec![5.]), Column::f64(vec![3.])],
        Some(volas_core::Index::new(None, IndexKind::Datetime(vec![timestamp].into(), volas_core::Tz::Utc)).unwrap()),
    ).unwrap()
}

fn forming_frame() -> PyDataFrame {
    let tag = "x".repeat(TAG_BYTES);
    let mut displayed = bar(0, 10., &tag);
    let directive = "ema:1@volume";
    let parsed = volas_directive::parse(directive).unwrap();
    let node = PyDataFrame::bind(&displayed, &parsed, directive).unwrap();
    volas_directive::frame_runtime::PreparedCache::prepare(
        &displayed, &std::sync::Arc::new(node), directive, 0, volas_core::IndicatorOptions::default(),
    ).unwrap().publish(&mut displayed).unwrap();
    let open = OpenPeriod::new(bar(0, 10., &tag)).unwrap();
    let frame = TimeFrame::from_label("1h").unwrap();
    let mut spec = AggSpec::ohlcv();
    spec.set("tag", volas_time::Agg::First);
    let aggregate = PeriodAggregate::new(&open, &spec, frame, &volas_core::Tz::Utc).unwrap();
    let tf = TfState::from_cumulated(frame, spec, Some(open), Some(aggregate), None);
    PyDataFrame::from_parts(displayed, Some(Box::new(tf)), None)
}

#[test]
fn refused_batch_probe_leaves_frame_unchanged() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let mut frame = forming_frame();
        let before = frame.inner.try_clone().unwrap();
        let continuation = frame.inner.continuation().unwrap();
        let mut incoming = bar(1, 2., "");
        incoming.append_new(&bar(2, 3., "")).unwrap();
        let tf = frame.tf.as_ref().unwrap();
        let mut layout = None;
        let bars = FoldLayout::admit_cached(
            &mut layout, Some(&frame.inner), tf.raw_bars_or_seed(), &incoming,
            |name| tf.cumulators.agg_for(name).as_combine_op(), tf.cumulators.reduction_options(),
        ).unwrap();
        let error = frame.fold_batch(&bars, &mut MemoryBudget::with_cap(Some(0))).unwrap_err();
        assert!(error.is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
        assert!(frame.inner.equals(&before));
        assert_eq!(frame.inner.continuation().unwrap(), continuation);
        assert_eq!(frame.tf.as_ref().unwrap().open.as_ref().unwrap().last_ts(), 0);
    });
}

fn assert_checkpoint_refusal_is_atomic(size: usize, align: usize) {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let mut frame = forming_frame();
        let mut reference = frame.copy().unwrap();
        // Keep the shared first tag while reserving the next typed checkpoint.
        let incoming = bar(1, 2., "");
        let (result, fired) = crate::entry_budget::refuse_next_layout(size, align, || frame.append_rows(&incoming));
        assert!(fired, "checkpoint allocation was not attempted");
        assert_eq!(frame.inner.column("volume").unwrap().get_f64(0), 10., "refused append changed displayed volume (append result: {result:?})");
        assert!(result.unwrap_err().is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
        assert!(frame.inner.equals(&reference.inner));
        assert_eq!(frame.inner.continuation().unwrap(), reference.inner.continuation().unwrap());
        assert!(!frame.inner.has_stale_computed());
        assert_eq!(frame.revision(), 0);

        let state = frame.tf.as_ref().unwrap();
        let open = state.open.as_ref().unwrap();
        let aggregate = state.aggregate.as_ref().unwrap();
        assert!(open.bars().equals(reference.tf.as_ref().unwrap().open.as_ref().unwrap().bars()));
        assert_eq!(open.last_ts(), 0);
        assert_eq!(state.open_key, None);
        assert!(aggregate.current().equals(open.bars()));
        assert!(aggregate.prefix(true).is_none());

        frame.append_rows(&incoming).unwrap();
        reference.append_rows(&incoming).unwrap();
        assert_eq!(frame.inner.column("volume").unwrap().get_f64(0), 12.);
        assert!(frame.inner.equals(&reference.inner));
        assert!(frame.inner.has_stale_computed());
        let state = frame.tf.as_ref().unwrap();
        let expected = reference.tf.as_ref().unwrap();
        assert!(state.open.as_ref().unwrap().bars().equals(expected.open.as_ref().unwrap().bars()));
        assert_eq!(state.open.as_ref().unwrap().last_ts(), 1);
        let aggregate = state.aggregate.as_ref().unwrap();
        assert!(aggregate.current().equals(expected.aggregate.as_ref().unwrap().current()));
        assert_eq!(aggregate.prefix(true).unwrap().column("volume").unwrap().get_f64(0), 10.);
    });
}

#[test]
fn same_period_append_reservation_failure_leaves_frame_unchanged() {
    assert_checkpoint_refusal_is_atomic(5 * CANDIDATE_CELL.size(), CANDIDATE_CELL.align());
}

#[test]
fn same_period_append_admission_failure_leaves_frame_unchanged() {
    // The per-column state size is the marginal cost of a one-row checkpoint.
    let quote = |width| {
        let columns = vec![Column::f64(vec![1.]); width];
        let names = (0..width).map(|i| format!("value_{i}")).collect();
        let raw = DataFrame::new(names, columns, None).unwrap();
        let layout = FoldLayout::new(&raw, |_| volas_core::CombineOp::Keep, Default::default()).unwrap();
        let mut budget = MemoryBudget::host_default();
        let _ = layout.seed_checkpoint(&raw, &[0], &mut budget).unwrap();
        budget.committed() as usize
    };
    assert_checkpoint_refusal_is_atomic(
        5 * (quote(2) - quote(1)), align_of::<volas_core::ReductionOptions>().max(align_of::<u128>()),
    );
}

#[test]
fn rust_cumulator_propagates_same_period_checkpoint_reservation_failure() {
    let tag = "x".repeat(TAG_BYTES);
    let seed = bar(0, 10., &tag);
    let next_tag = "y".repeat(TAG_BYTES + 2);
    let incoming = bar(1, 2., &next_tag);
    let frame = TimeFrame::from_label("1h").unwrap();
    let mut spec = AggSpec::ohlcv();
    spec.set("tag", volas_time::Agg::Last);
    let mut cum = volas_time::Cumulator::new(frame, spec);
    cum.append(&seed).unwrap();

    let (result, fired) = crate::entry_budget::refuse_next_layout(
        next_tag.len(), align_of::<u8>(), || cum.append(&incoming),
    );
    assert!(fired, "checkpoint allocation was not attempted: {result:?}");
    assert!(matches!(&result, Err(volas_core::VolasError::Memory(message)) if message.contains("fold checkpoint text")), "{result:?}");
    assert!(cum.last().unwrap().unwrap().equals(&seed));
    cum.append(&incoming).unwrap();
    let (output, open, _, _) = cum.into_parts().unwrap();
    assert_eq!(output.column("volume").unwrap().get_f64(0), 12.);
    assert!(output.column("tag").unwrap().equals(incoming.column("tag").unwrap()));
    assert_eq!(open.unwrap().last_ts(), 1);
}

#[test]
fn restored_rejects_non_datetime_frame_at_owner() {
    crate::entry_budget::initialize();
    Python::attach(|_py| {
        let plain = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64(vec![1.0, 2.0])],
            None,
        )
        .unwrap();
        let tf = TimeFrame::from_label("1h").unwrap();
        let spec = AggSpec::new(volas_time::Agg::Last, Vec::new());
        assert!(TfState::restored(&plain, tf, spec, None, false, None).is_err());
    });
}

#[test]
fn defer_non_memory_propagates_memory_and_defers_other_errors() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let mem = defer_non_memory::<usize>(Err(volas_core::VolasError::Memory("oom".into())));
        assert!(mem.unwrap_err().is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
        let ovf = defer_non_memory::<usize>(Err(volas_core::VolasError::Overflow("ovf".into())));
        assert_eq!(ovf.unwrap(), None);
        assert_eq!(defer_non_memory::<usize>(Ok(7)).unwrap(), Some(7));
    });
}
