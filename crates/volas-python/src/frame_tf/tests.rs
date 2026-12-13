use pyo3::{PyResult, Python};
use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, Tz};
use volas_directive::live::LiveFrame;
use volas_time::{Agg, AggSpec, Cumulator, FormingBar, TimeFrame};

use crate::errors::pyerr;
use crate::frame::PyDataFrame;

impl PyDataFrame {
    fn fold_append(&mut self, fine: &DataFrame) -> PyResult<()> {
        self.fold_append_in_budget(fine, &mut MemoryBudget::host_default())
    }

    fn fold_append_in_budget(
        &mut self,
        fine: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> PyResult<()> {
        let tf = self.tf.as_deref_mut().expect("fold_append on a plain frame");
        self.inner.fold_append_in(tf, fine, budget).map_err(pyerr)
    }
}

const TAG_BYTES: usize = 137;

fn bar(timestamp: i64, volume: f64, tag: &str) -> DataFrame {
    DataFrame::new(
        ["volume", "tag", "open", "high", "low"]
            .map(str::to_owned)
            .into(),
        vec![
            Column::f64(vec![volume]),
            Column::str(vec![tag.into()]),
            Column::f64(vec![4.]),
            Column::f64(vec![5.]),
            Column::f64(vec![3.]),
        ],
        Some(Index::new(None, IndexKind::Datetime(vec![timestamp].into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

fn forming_frame() -> PyDataFrame {
    let tag = "x".repeat(TAG_BYTES);
    let mut displayed = LiveFrame::new(bar(0, 10., &tag)).unwrap();
    let directive = "ema:1@volume";
    let parsed = volas_directive::parse(directive).unwrap();
    let node = PyDataFrame::bind(&displayed, &parsed).unwrap();
    volas_directive::PreparedCache::prepare(
        &displayed,
        &node,
        directive,
        0,
        volas_compute::IndicatorOptions::default(),
    )
    .unwrap()
    .publish(&mut displayed)
    .unwrap();
    let tf = TimeFrame::from_label("1h").unwrap();
    let mut spec = AggSpec::ohlcv();
    spec.set("tag", Agg::First);
    let forming = FormingBar::from_bars(
        bar(0, 10., &tag),
        tf,
        spec,
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    PyDataFrame::from_parts(displayed, Some(Box::new(forming)))
}

#[test]
fn refused_batch_probe_leaves_frame_unchanged() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let mut frame = forming_frame();
        let before = frame.inner.frame().try_clone().unwrap();
        let continuation = frame.inner.continuation().unwrap();
        let mut incoming = bar(1, 2., "");
        incoming.append(&bar(2, 3., "")).unwrap();
        let error = frame
            .fold_append_in_budget(&incoming, &mut MemoryBudget::with_cap(Some(0)))
            .unwrap_err();
        assert!(error.is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
        assert!(frame.inner.frame().equals(&before));
        assert_eq!(frame.inner.continuation().unwrap(), continuation);
        assert_eq!(frame.tf.as_ref().unwrap().last_ts(), Some(0));
    });
}

#[test]
fn same_period_append_updates_forming_bar_and_marks_computed_stale() {
    crate::entry_budget::initialize();
    Python::attach(|_py| {
        let mut frame = forming_frame();
        let incoming = bar(1, 2., "");
        frame.append_rows(&incoming).unwrap();
        assert_eq!(frame.inner.frame().column("volume").unwrap().get_f64(0), 12.);
        assert!(frame.inner.has_stale_computed());
        assert_eq!(frame.tf.as_ref().unwrap().last_ts(), Some(1));
        assert_eq!(
            frame
                .tf
                .as_ref()
                .unwrap()
                .bars()
                .unwrap()
                .height(),
            2
        );
    });
}

#[test]
fn rust_cumulator_propagates_same_period_checkpoint_reservation_failure() {
    let tag = "x".repeat(TAG_BYTES);
    let seed = bar(0, 10., &tag);
    let next_tag = "y".repeat(TAG_BYTES + 2);
    let incoming = bar(1, 2., &next_tag);
    let frame = TimeFrame::from_label("1h").unwrap();
    let mut spec = AggSpec::ohlcv();
    spec.set("tag", Agg::Last);
    let mut cum = Cumulator::new(frame, spec);
    let mut budget = MemoryBudget::host_default();
    cum.append(&seed, &mut budget).unwrap();

    let (result, fired) = crate::entry_budget::refuse_next_layout(
        next_tag.len(),
        align_of::<u8>(),
        || cum.append(&incoming, &mut budget),
    );
    assert!(fired, "checkpoint allocation was not attempted: {result:?}");
    assert!(
        matches!(&result, Err(volas_core::VolasError::Memory(message)) if message.contains("fold checkpoint text")),
        "{result:?}"
    );
    assert!(cum.last(&mut budget).unwrap().unwrap().equals(&seed));
    cum.append(&incoming, &mut budget).unwrap();
    let (output, forming) = cum.into_parts(&mut budget).unwrap();
    assert_eq!(output.column("volume").unwrap().get_f64(0), 12.);
    assert!(output
        .column("tag")
        .unwrap()
        .equals(incoming.column("tag").unwrap()));
    assert_eq!(forming.unwrap().last_ts(), Some(1));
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
        let spec = AggSpec::new(Agg::Last, Vec::new());
        assert!(FormingBar::from_restored(&plain, tf, spec, None, None).is_err());
    });
}

#[test]
fn same_period_append_reservation_failure_leaves_frame_unchanged() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let tag = "x".repeat(TAG_BYTES);
        let next_tag = "y".repeat(TAG_BYTES + 2);
        let mut displayed = LiveFrame::new(bar(0, 10., &tag)).unwrap();
        let directive = "ema:1@volume";
        let parsed = volas_directive::parse(directive).unwrap();
        let node = PyDataFrame::bind(&displayed, &parsed).unwrap();
        volas_directive::PreparedCache::prepare(
            &displayed,
            &node,
            directive,
            0,
            volas_compute::IndicatorOptions::default(),
        )
        .unwrap()
        .publish(&mut displayed)
        .unwrap();
        let tf = TimeFrame::from_label("1h").unwrap();
        let mut spec = AggSpec::ohlcv();
        spec.set("tag", Agg::Last);
        let forming = FormingBar::from_bars(
            bar(0, 10., &tag),
            tf,
            spec,
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
        let mut frame = PyDataFrame::from_parts(displayed, Some(Box::new(forming)));
        let mut reference = frame.copy().unwrap();
        let incoming = bar(1, 2., &next_tag);

        let (result, fired) =
            crate::entry_budget::refuse_next_layout(next_tag.len(), align_of::<u8>(), || {
                frame.append_rows(&incoming)
            });
        assert!(fired, "checkpoint allocation was not attempted");
        assert!(result
            .unwrap_err()
            .is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
        assert_eq!(
            frame.inner.frame().column("volume").unwrap().get_f64(0),
            10.
        );
        assert!(frame.inner.frame().equals(reference.inner.frame()));
        assert_eq!(
            frame.inner.continuation().unwrap(),
            reference.inner.continuation().unwrap()
        );
        assert!(!frame.inner.has_stale_computed());
        assert_eq!(frame.tf.as_ref().unwrap().last_ts(), Some(0));
        assert!(frame
            .tf
            .as_ref()
            .unwrap()
            .bars()
            .unwrap()
            .equals(reference.tf.as_ref().unwrap().bars().unwrap()));

        frame.append_rows(&incoming).unwrap();
        reference.append_rows(&incoming).unwrap();
        assert_eq!(
            frame.inner.frame().column("volume").unwrap().get_f64(0),
            12.
        );
        assert!(frame.inner.frame().equals(reference.inner.frame()));
        assert!(frame.inner.has_stale_computed());
        assert_eq!(frame.tf.as_ref().unwrap().last_ts(), Some(1));
        assert!(frame
            .tf
            .as_ref()
            .unwrap()
            .bars()
            .unwrap()
            .equals(reference.tf.as_ref().unwrap().bars().unwrap()));
    });
}

#[test]
fn same_period_append_admission_failure_leaves_frame_unchanged() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let mut frame = forming_frame();
        let mut reference = frame.copy().unwrap();
        let incoming = bar(1, 2., "");

        let err = frame
            .fold_append_in_budget(&incoming, &mut MemoryBudget::with_cap(Some(1)))
            .unwrap_err();
        assert!(err.is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
        assert_eq!(
            frame.inner.frame().column("volume").unwrap().get_f64(0),
            10.
        );
        assert!(frame.inner.frame().equals(reference.inner.frame()));
        assert_eq!(
            frame.inner.continuation().unwrap(),
            reference.inner.continuation().unwrap()
        );
        assert!(!frame.inner.has_stale_computed());
        assert_eq!(frame.tf.as_ref().unwrap().last_ts(), Some(0));
        assert!(frame
            .tf
            .as_ref()
            .unwrap()
            .bars()
            .unwrap()
            .equals(reference.tf.as_ref().unwrap().bars().unwrap()));

        frame.append_rows(&incoming).unwrap();
        reference.append_rows(&incoming).unwrap();
        assert_eq!(
            frame.inner.frame().column("volume").unwrap().get_f64(0),
            12.
        );
        assert!(frame.inner.frame().equals(reference.inner.frame()));
        assert!(frame.inner.has_stale_computed());
        assert_eq!(frame.tf.as_ref().unwrap().last_ts(), Some(1));
        assert!(frame
            .tf
            .as_ref()
            .unwrap()
            .bars()
            .unwrap()
            .equals(reference.tf.as_ref().unwrap().bars().unwrap()));
    });
}

#[test]
fn fold_append_in_budget_enforces_budget_during_live_append() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let mut frame = forming_frame();
        // New hour bar so fold_batch_checked emits a new row and append_folded must append it.
        let mut incoming = bar(3_600_000_000_000, 5., &"z".repeat(4096));
        for i in 1..64_i64 {
            incoming.append(&bar(3_600_000_000_000 * (i + 1), 5. + i as f64, &"z".repeat(4096))).unwrap();
        }
        // Measure what fold_batch_checked alone commits so we can cap right above it (below append_folded).
        let mut probe_tf = frame.tf.as_deref().unwrap().clone();
        let mut probe_budget = MemoryBudget::host_default();
        let (folded, _) = probe_tf
            .fold_batch_checked(&incoming, &Tz::Utc, None, &mut probe_budget, |name, value| {
                frame.inner.check_history_integer(name, value)
            })
            .unwrap();
        assert!(folded.height() > 1);
        let cap = (probe_budget.committed() as u64).saturating_add(64);
        let mut tight = MemoryBudget::with_cap(Some(cap));
        let err = frame
            .fold_append_in_budget(&incoming, &mut tight)
            .expect_err("append_folded_in must obey caller budget");
        assert!(err.is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
        assert_eq!(
            tight.committed(),
            0,
            "failed fold_append_in_budget must roll back fold_batch_checked charges",
        );

        // On success, the transient folded batch DataFrame must not remain double-charged.
        let mut ok_budget = MemoryBudget::host_default();
        let mut frame_for_live = frame
            .inner
            .try_clone(&mut MemoryBudget::host_default())
            .unwrap();
        let mut live_only = MemoryBudget::host_default();
        frame_for_live
            .append_folded(&folded, false, &mut live_only)
            .unwrap();
        frame.fold_append_in_budget(&incoming, &mut ok_budget).unwrap();
        let rows_bytes: u128 = folded
            .columns()
            .iter()
            .map(volas_core::Column::storage_bytes)
            .sum::<u128>()
            + volas_core::index_storage_bytes(folded.index());
        assert!(rows_bytes > 0);
        assert!(
            ok_budget.committed() <= probe_budget.committed() + live_only.committed() - rows_bytes,
            "fold_append_in_budget double-charged transient folded rows: committed={}, probe={}, live={}, rows={}",
            ok_budget.committed(),
            probe_budget.committed(),
            live_only.committed(),
            rows_bytes,
        );
        assert!(
            ok_budget.committed() > live_only.committed(),
            "fold_append_in_budget must retain staged forming-bar state: committed={}, live={}",
            ok_budget.committed(),
            live_only.committed(),
        );
    });
}

#[test]
fn fold_append_in_budget_retains_forming_bar_state_for_same_period_bars() {
    crate::entry_budget::initialize();
    Python::attach(|_py| {
        let mut frame = forming_frame();
        // 50 fine bars inside the SAME open hour [0, 3600s): staged_tf grows by 50 rows
        // (~200 KiB of strings) while only 1 coarse row is updated on LiveFrame.
        let mut incoming = bar(60_000_000_000, 2.0, &"m".repeat(4096));
        for i in 1..50_i64 {
            incoming
                .append(&bar(60_000_000_000 * (i + 1), 2.0 + i as f64, &"m".repeat(4096)))
                .unwrap();
        }
        let mut probe_tf = frame.tf.as_deref().unwrap().clone();
        let mut probe_budget = MemoryBudget::host_default();
        let (folded, replaces_forming) = probe_tf
            .fold_batch_checked(&incoming, &Tz::Utc, None, &mut probe_budget, |name, value| {
                frame.inner.check_history_integer(name, value)
            })
            .unwrap();
        assert_eq!(folded.height(), 1);
        assert!(replaces_forming);

        let mut frame_for_live = frame
            .inner
            .try_clone(&mut MemoryBudget::host_default())
            .unwrap();
        let mut live_only = MemoryBudget::host_default();
        frame_for_live
            .append_folded(&folded, replaces_forming, &mut live_only)
            .unwrap();

        let mut ok_budget = MemoryBudget::host_default();
        frame.fold_append_in_budget(&incoming, &mut ok_budget).unwrap();
        let retained_fine_strings = 50_u128 * 4096;
        assert!(
            ok_budget.committed() >= live_only.committed() + retained_fine_strings,
            "same-period fold_append_in_budget must keep retained forming-bar fine rows committed: committed={}, live={}, retained_min={}",
            ok_budget.committed(),
            live_only.committed(),
            retained_fine_strings,
        );
    });
}

#[test]
fn fold_append_maps_tz_awareness_mismatch_from_volas_time() {
    crate::entry_budget::initialize();
    Python::attach(|py| {
        let mut frame = forming_frame();
        let before = frame.inner.frame().try_clone().unwrap();
        let empty_naive = DataFrame::new(
            ["volume", "tag", "open", "high", "low"]
                .map(str::to_owned)
                .into(),
            vec![
                Column::f64(vec![]),
                Column::str(vec![]),
                Column::f64(vec![]),
                Column::f64(vec![]),
                Column::f64(vec![]),
            ],
            Some(Index::new(None, IndexKind::Datetime(vec![].into(), Tz::Naive)).unwrap()),
        )
        .unwrap();
        let err = frame.fold_append(&empty_naive).unwrap_err();
        assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py));
        assert_eq!(
            err.value(py).to_string(),
            "cannot append a tz-naive bar to a tz-aware period-aggregated DataFrame"
        );
        assert!(frame.inner.frame().equals(&before));
        assert_eq!(frame.tf.as_ref().unwrap().last_ts(), Some(0));
    });
}
