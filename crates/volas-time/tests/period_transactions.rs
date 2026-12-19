mod support;
use support::{capped_budget, tracked_budget};

use volas_core::{
    datetime, Column, DataFrame, Index, IndexKind, MemoryBudget, SliceMode, Tz, Validity,
    VolasError,
};
use volas_time::{
    aggregate_period, cumulate, AggSpec, CombineOp, Cumulator, FoldOutcome, FormingBar, FormingEdit,
    TimeError, TimeFrame,
};

fn fine(ticks: &[i64], values: &[i64], tz: &Tz) -> DataFrame {
    DataFrame::new(
        vec!["volume".into()], vec![Column::i64(values.to_vec())],
        Some(Index::new(Some("time".into()), IndexKind::Datetime(ticks.to_vec().into(), tz.clone())).unwrap()),
    ).unwrap()
}

fn append<'a, 'e>(
    holder: &'a mut FormingBar,
    input: &'e DataFrame,
    tz: &'e Tz,
    budget: &mut MemoryBudget,
) -> Result<volas_time::FormingTransition<'a, 'e>, TimeError> {
    holder.prepare(FormingEdit::Append { fine: input, tz, index_name: Some("time") }, |_, _| Ok(()), budget)
}

#[test]
fn grouped_and_incremental_folds_agree_on_bits_and_validity() {
    let sec = 1_000_000_000;
    let ticks = vec![0, 1, 2, sec, sec + 1];
    let nan = f64::from_bits(0x7ff8_0000_0000_0abc);
    let frame = DataFrame::new(
        vec!["volume".into(), "last".into(), "count".into()],
        vec![
            Column::f64(vec![1e16, 1.0, -1e16, -0.0, -0.0]),
            Column::f64_with(vec![0.0, 0.0, nan, 12.0, 0.0],
                Validity::from_valid_iter(5, [false, false, true, false, false]).unwrap()).unwrap(),
            Column::f64(vec![nan; 5]),
        ],
        Some(Index::new(None, IndexKind::Datetime(ticks.into(), Tz::Utc)).unwrap()),
    ).unwrap();
    let spec = AggSpec::new(CombineOp::Sum, [
        ("last".into(), CombineOp::Replace), ("count".into(), CombineOp::Count),
    ]);
    let expected = cumulate(&frame, TimeFrame::Sec1, &spec).unwrap();
    let (handle, mut budget) = tracked_budget();
    let mut stream = Cumulator::new(TimeFrame::Sec1, spec);
    for i in 0..frame.height() {
        let single = frame.slice_rows_in_budget(
            i, i + 1, SliceMode::ReadOnly, &mut MemoryBudget::unbounded(),
        ).unwrap();
        stream.append(&single, &mut budget).unwrap();
    }
    let output = stream.frame(&mut budget).unwrap();
    assert!(output.equals(&expected));
    for (actual, expected) in output.columns().iter().zip(expected.columns()) {
        for i in 0..actual.len() {
            assert_eq!(actual.is_valid(i), expected.is_valid(i));
            if actual.is_valid(i) && actual.dtype().is_float() {
                assert_eq!(actual.get_f64(i).to_bits(), expected.get_f64(i).to_bits());
            }
        }
    }
    assert_eq!(output.columns()[0].as_f64().unwrap()[0], 1.0);
    assert_eq!(output.columns()[1].as_f64().unwrap()[0].to_bits(), nan.to_bits());
    assert!(!output.columns()[1].is_valid(1));
    assert!(handle.committed() > 0);
    drop((stream, output, frame, expected));
    assert_eq!(handle.committed(), 0);
}

#[test]
fn resend_and_rollover_keep_both_dst_hours() {
    let ny = Tz::parse("America/New_York").unwrap();
    let at = |stamp| datetime::parse_ns(stamp).unwrap();
    let early = at("2024-11-03 05:12:00");
    let latest = at("2024-11-03 05:59:00");
    let repeated = at("2024-11-03 06:01:00");
    let spec = AggSpec::new(CombineOp::Sum, []);
    let initial = fine(&[early, latest], &[4, 7], &ny);
    let corrected = fine(&[early, latest, repeated], &[4, 8, 32], &ny);
    let append_rows = fine(&[latest, repeated], &[8, 32], &Tz::Utc);
    let batch = cumulate(&corrected, TimeFrame::Hour1, &spec).unwrap();
    let mut budget = MemoryBudget::unbounded();
    let mut forming = FormingBar::from_bars(initial, TimeFrame::Hour1, spec, &mut budget).unwrap();
    let next = append(&mut forming, &append_rows, &ny, &mut budget).unwrap();
    assert!(next.replaces_last());
    assert!(next.rows().unwrap().equals(&batch));
    assert_eq!(next.rows().unwrap().columns()[0].as_i64().unwrap(), [12, 32]);
    next.land();
    assert_eq!(forming.open_key(), Some(at("2024-11-03 06:00:00")));
    assert!(forming.bars().unwrap().equals(&fine(&[repeated], &[32], &ny)));
}

#[test]
fn a_later_history_rejection_keeps_the_open_period_and_ledger() {
    let sec = 1_000_000_000;
    let (handle, mut budget) = tracked_budget();
    let mut forming = FormingBar::from_bars(
        fine(&[0], &[4], &Tz::Utc), TimeFrame::Sec1, AggSpec::ohlcv(), &mut budget,
    ).unwrap();
    let old = forming.bars().unwrap().try_clone_in_budget(&mut budget).unwrap();
    let held = handle.committed();
    let rows = fine(&[1, sec, 2 * sec], &[2, 3, 11], &Tz::Utc);
    let result = forming
        .prepare(
            FormingEdit::Append { fine: &rows, tz: &Tz::Utc, index_name: None },
            |_, value| if value == 11 { Err(VolasError::PrecisionLoss("history value".into())) } else { Ok(()) },
            &mut budget,
        )
        .err();
    assert!(matches!(result, Some(TimeError::Core(VolasError::PrecisionLoss(_)))));
    assert_eq!(handle.committed(), held);
    assert!(forming.bars().unwrap().equals(&old));
    {
        let next = append(&mut forming, &rows, &Tz::Utc, &mut budget).unwrap();
        assert_eq!(next.rows().unwrap().columns()[0].as_i64().unwrap(), [6, 3, 11]);
        drop(next);
    }
    assert_eq!(handle.committed(), held);
    assert!(forming.bars().unwrap().equals(&old));
}

#[test]
fn refusing_with_an_old_view_held_preserves_both_and_allows_retry() {
    let (handle, mut budget) = capped_budget(256 * 1024);
    let mut forming = FormingBar::from_bars(
        fine(&[0, 1, 2], &[3, 5, 7], &Tz::Utc), TimeFrame::Sec1, AggSpec::ohlcv(), &mut budget,
    ).unwrap();
    let old = forming.bars().unwrap().try_clone_in_budget(&mut budget).unwrap();
    let before = handle.committed();
    let remaining = handle.limit() - before;
    let ballast = {
        let mut scope = budget.scope();
        let mut sink = scope.sink("held allocation");
        sink.reserve(1, remaining).unwrap()
    };
    let full = handle.committed();
    let correction = fine(&[2], &[11], &Tz::Utc);
    assert!(matches!(
        append(&mut forming, &correction, &Tz::Utc, &mut budget),
        Err(TimeError::Core(VolasError::Memory(_)))
    ));
    assert_eq!(handle.committed(), full);
    assert!(forming.bars().unwrap().equals(&old));
    drop(ballast);
    assert_eq!(handle.committed(), before);
    let next = append(&mut forming, &correction, &Tz::Utc, &mut budget).unwrap();
    assert_eq!(next.rows().unwrap().columns()[0].as_i64().unwrap(), [19]);
    next.land();
    assert_eq!(old.columns()[0].as_i64().unwrap(), [3, 5, 7]);
    assert_eq!(forming.bars().unwrap().columns()[0].as_i64().unwrap(), [3, 5, 11]);
    drop((old, forming));
    assert_eq!(handle.committed(), 0);
}

#[test]
fn restore_then_resend_uses_the_prior_fold_and_releases_receipt_storage() {
    let spec = AggSpec::new(CombineOp::Sum, []);
    let raw = fine(&[0, 1, 2], &[i64::MAX, 1, -1], &Tz::Utc);
    let display = aggregate_period(&raw, &spec, TimeFrame::Sec1, &Tz::Utc).unwrap();
    let (source_handle, mut source) = tracked_budget();
    let mut live = FormingBar::from_bars(raw, TimeFrame::Sec1, spec.clone(), &mut source).unwrap();
    let record = {
        let mut scope = source.scope();
        let record = {
            let mut sink = scope.sink("time record");
            let mut record = sink.vec(0).unwrap();
            live.encode_state(&mut record, &mut sink).unwrap();
            record
        };
        scope.commit();
        record
    };
    let (restored_handle, mut restored_budget) = tracked_budget();
    let mut restored = FormingBar::restore(&display, record.as_slice(), &mut restored_budget).unwrap();
    let replacement = fine(&[2], &[-2], &Tz::Utc);
    for (holder, budget) in [(&mut live, &mut source), (&mut restored, &mut restored_budget)] {
        let FoldOutcome::Updated { row, replaced_last_fine: true } = holder.fold_bar(&replacement, 0, budget).unwrap()
            else { panic!("expected a resend") };
        assert_eq!(row.columns()[0].as_i64().unwrap(), [i64::MAX - 1]);
        assert_eq!(holder.bars().unwrap().columns()[0].as_i64().unwrap(), [i64::MAX, 1, -2]);
    }
    drop((record, live, restored, display, spec));
    assert_eq!(source_handle.committed(), 0);
    assert_eq!(restored_handle.committed(), 0);
}

#[test]
fn exact_peak_companion_publication_uses_unique_tail_without_cloning_bars() {
    let n = 4_096usize;
    let ticks: Vec<i64> = (0..n as i64).collect();
    let values: Vec<i64> = vec![1; n];
    let spec = AggSpec::new(CombineOp::Sum, []);
    let (handle, mut budget) = capped_budget(512 * 1024);
    let initial = fine(&ticks, &values, &Tz::Utc);
    let mut forming = FormingBar::from_bars(initial, TimeFrame::Hour1, spec.clone(), &mut budget).unwrap();
    let mut companion = aggregate_period(forming.bars().unwrap(), &spec, TimeFrame::Hour1, &Tz::Utc)
        .unwrap()
        .try_clone_in_budget(&mut budget)
        .unwrap();
    // Reserve headroom so cloning the 64 KiB+ fine bars would exceed the cap,
    // while an in-place unique-tail resend plus companion row update fits.
    let headroom = 16 * 1024u128;
    let reserve_bytes = (handle.limit() - handle.committed()).saturating_sub(headroom);
    let ballast = {
        let mut scope = budget.scope();
        let mut sink = scope.sink("tight companion headroom");
        sink.reserve(1, reserve_bytes).unwrap()
    };
    let resend = fine(&[(n - 1) as i64], &[10], &Tz::Utc);
    {
        let next = append(&mut forming, &resend, &Tz::Utc, &mut budget).unwrap();
        assert!(next.replaces_last());
        companion.append_in_window(next.rows().unwrap(), 0, 0, &mut budget).unwrap();
        next.land();
    }
    assert_eq!(forming.bars().unwrap().height(), n);
    assert_eq!(companion.columns()[0].as_i64().unwrap(), [(n - 1) as i64 + 10]);
    drop((ballast, companion, forming, resend, spec));
    assert_eq!(handle.committed(), 0);
}

#[test]
fn foreign_ledger_cancellation_rolls_back_cross_ledger_charges() {
    let (source_handle, mut source) = tracked_budget();
    let mut forming = FormingBar::from_bars(
        fine(&[0, 1], &[3, 5], &Tz::Utc), TimeFrame::Sec1, AggSpec::ohlcv(), &mut source,
    ).unwrap();
    let source_before = source_handle.committed();
    assert!(source_before > 0);

    let (serving_handle, mut serving) = tracked_budget();
    assert_eq!(serving_handle.committed(), 0);
    let replacement = fine(&[1], &[9], &Tz::Utc);
    {
        let next = append(&mut forming, &replacement, &Tz::Utc, &mut serving).unwrap();
        assert!(next.replaces_last());
        assert_eq!(next.rows().unwrap().columns()[0].as_i64().unwrap(), [12]);
        assert!(serving_handle.committed() >= source_before);
        drop(next);
    }
    assert_eq!(serving_handle.committed(), 0);
    assert_eq!(source_handle.committed(), source_before);
    assert_eq!(forming.bars().unwrap().columns()[0].as_i64().unwrap(), [3, 5]);

    {
        let next = append(&mut forming, &replacement, &Tz::Utc, &mut serving).unwrap();
        assert_eq!(next.rows().unwrap().columns()[0].as_i64().unwrap(), [12]);
        next.land();
    }
    assert!(serving_handle.committed() > 0);
    assert_eq!(forming.bars().unwrap().columns()[0].as_i64().unwrap(), [3, 9]);
    drop((forming, replacement));
    assert_eq!(source_handle.committed(), 0);
    assert_eq!(serving_handle.committed(), 0);
}
