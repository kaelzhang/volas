mod support;
use support::{
    ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded,
    assert_ar7_reclaimed,
};

use volas_core::budget::MemoryBudget;
use volas_core::{
    datetime, Column, DataFrame, Index, IndexKind, SliceMode, Tz, Validity, VolasError,
};
use volas_time::{
    aggregate_period, cumulate, AggSpec, CombineOp, Cumulator, FoldOutcome, FormingBar,
    FormingEdit, TimeError, TimeFrame,
};

fn fine(ticks: &[i64], values: &[i64], tz: &Tz) -> DataFrame {
    DataFrame::new(
        vec!["volume".into()],
        vec![Column::i64(values.to_vec())],
        Some(
            Index::new(
                Some("time".into()),
                IndexKind::Datetime(ticks.to_vec().into(), tz.clone()),
            )
            .unwrap(),
        ),
    )
    .unwrap()
}

fn append<'a, 'e>(
    holder: &'a mut FormingBar,
    input: &'e DataFrame,
    tz: &'e Tz,
    budget: &mut MemoryBudget,
) -> Result<volas_time::FormingTransition<'a, 'e>, TimeError> {
    holder.prepare(
        FormingEdit::Append {
            fine: input,
            tz,
            index_name: Some("time"),
        },
        |_, _| Ok(()),
        budget,
    )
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
            Column::f64_with(
                vec![0.0, 0.0, nan, 12.0, 0.0],
                Validity::from_valid_iter(5, [false, false, true, false, false]).unwrap(),
            )
            .unwrap(),
            Column::f64(vec![nan; 5]),
        ],
        Some(Index::new(None, IndexKind::Datetime(ticks.into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let spec = AggSpec::new(
        CombineOp::Sum,
        [
            ("last".into(), CombineOp::Replace),
            ("count".into(), CombineOp::Count),
        ],
    );
    let expected = cumulate(&frame, TimeFrame::Sec1, &spec).unwrap();
    let mut budget = ar7_tracked_budget();
    let mut stream = Cumulator::new(TimeFrame::Sec1, spec);
    for i in 0..frame.height() {
        let single = frame
            .slice_rows_funded(i, i + 1, SliceMode::ReadOnly, &MemoryBudget::tracked())
            .unwrap();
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
    assert_eq!(
        output.columns()[1].as_f64().unwrap()[0].to_bits(),
        nan.to_bits()
    );
    assert!(!output.columns()[1].is_valid(1));
    assert!(budget.report().reserved_bytes > 0);
    drop((stream, output, frame, expected));
    assert_ar7_reclaimed(&budget, 1);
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
    let mut budget = MemoryBudget::tracked();
    let mut forming = FormingBar::from_bars(initial, TimeFrame::Hour1, spec, &mut budget).unwrap();
    let next = append(&mut forming, &append_rows, &ny, &mut budget).unwrap();
    assert!(next.replaces_last());
    assert!(next.rows().unwrap().equals(&batch));
    assert_eq!(next.rows().unwrap().columns()[0].as_i64().unwrap(), [12, 32]);
    next.land();
    assert_eq!(forming.open_key(), Some(at("2024-11-03 06:00:00")));
    assert!(forming
        .bars()
        .unwrap()
        .equals(&fine(&[repeated], &[32], &ny)));
}

#[test]
fn a_later_history_rejection_keeps_the_open_period_and_ledger() {
    let sec = 1_000_000_000;
    let mut budget = ar7_tracked_budget();
    let mut forming = FormingBar::from_bars(
        fine(&[0], &[4], &Tz::Utc),
        TimeFrame::Sec1,
        AggSpec::ohlcv(),
        &mut budget,
    )
    .unwrap();
    let old = forming.bars().unwrap().try_clone_funded(&budget).unwrap();
    let held = budget.report().reserved_bytes;
    let rows = fine(&[1, sec, 2 * sec], &[2, 3, 11], &Tz::Utc);
    let result = forming
        .prepare(
            FormingEdit::Append {
                fine: &rows,
                tz: &Tz::Utc,
                index_name: None,
            },
            |_, value| {
                if value == 11 {
                    Err(VolasError::PrecisionLoss("history value".into()))
                } else {
                    Ok(())
                }
            },
            &mut budget,
        )
        .err();
    assert!(matches!(
        result,
        Some(TimeError::Core(VolasError::PrecisionLoss(_)))
    ));
    assert_eq!(budget.report().reserved_bytes, held);
    assert!(forming.bars().unwrap().equals(&old));
    {
        let next = append(&mut forming, &rows, &Tz::Utc, &mut budget).unwrap();
        assert_eq!(
            next.rows().unwrap().columns()[0].as_i64().unwrap(),
            [6, 3, 11]
        );
        drop(next);
    }
    assert_eq!(budget.report().reserved_bytes, held);
    assert!(forming.bars().unwrap().equals(&old));
}

#[test]
fn refusing_with_an_old_view_held_preserves_both_and_allows_retry() {
    let mut budget = ar7_capped_budget_with_quantum(256 * 1024, 64);
    let mut forming = FormingBar::from_bars(
        fine(&[0, 1, 2], &[3, 5, 7], &Tz::Utc),
        TimeFrame::Sec1,
        AggSpec::ohlcv(),
        &mut budget,
    )
    .unwrap();
    let old = forming.bars().unwrap().try_clone_funded(&budget).unwrap();
    let before = budget.report().reserved_bytes;
    let remaining = budget.limit() - before;
    let ballast = budget
        .try_reserve(u128::from(remaining), "held allocation")
        .unwrap();
    let full = budget.report().reserved_bytes;
    let correction = fine(&[2], &[11], &Tz::Utc);
    assert!(matches!(
        append(&mut forming, &correction, &Tz::Utc, &mut budget),
        Err(TimeError::Core(VolasError::Memory(_)))
    ));
    assert_eq!(budget.report().reserved_bytes, full);
    assert!(budget.report().refusal_count >= 1);
    assert_ar7_cap_bounded(&budget);
    assert!(forming.bars().unwrap().equals(&old));
    drop(ballast);
    assert_eq!(budget.report().reserved_bytes, before);
    let next = append(&mut forming, &correction, &Tz::Utc, &mut budget).unwrap();
    assert_eq!(next.rows().unwrap().columns()[0].as_i64().unwrap(), [19]);
    next.land();
    assert_eq!(old.columns()[0].as_i64().unwrap(), [3, 5, 7]);
    assert_eq!(
        forming.bars().unwrap().columns()[0].as_i64().unwrap(),
        [3, 5, 11]
    );
    drop((old, forming));
    assert_ar7_reclaimed(&budget, 1);
}

#[test]
fn restore_then_resend_uses_the_prior_fold_and_releases_receipt_storage() {
    let spec = AggSpec::new(CombineOp::Sum, []);
    let raw = fine(&[0, 1, 2], &[i64::MAX, 1, -1], &Tz::Utc);
    let display = aggregate_period(&raw, &spec, TimeFrame::Sec1, &Tz::Utc).unwrap();
    let mut source = ar7_tracked_budget();
    let mut live = FormingBar::from_bars(raw, TimeFrame::Sec1, spec.clone(), &mut source).unwrap();
    let mut rec_res = source.try_reserve(0, "time record").unwrap();
    let mut record = Vec::new();
    live.encode_state_funded(&mut record, &mut rec_res).unwrap();

    let mut restored_budget = ar7_tracked_budget();
    let mut restored = FormingBar::restore_funded(&display, &record, &restored_budget).unwrap();
    let replacement = fine(&[2], &[-2], &Tz::Utc);
    for (holder, budget) in [(&mut live, &mut source), (&mut restored, &mut restored_budget)] {
        let FoldOutcome::Updated {
            row,
            replaced_last_fine: true,
        } = holder.fold_bar(&replacement, 0, budget).unwrap()
        else {
            panic!("expected a resend");
        };
        assert_eq!(row.columns()[0].as_i64().unwrap(), [i64::MAX - 1]);
        assert_eq!(
            holder.bars().unwrap().columns()[0].as_i64().unwrap(),
            [i64::MAX, 1, -2]
        );
    }
    drop((record, rec_res, live, restored, display, spec));
    assert_ar7_reclaimed(&source, 1);
    assert_ar7_reclaimed(&restored_budget, 1);
}

#[test]
fn exact_peak_companion_publication_uses_unique_tail_without_cloning_bars() {
    let n = 4_096usize;
    let ticks: Vec<i64> = (0..n as i64).collect();
    let values: Vec<i64> = vec![1; n];
    let spec = AggSpec::new(CombineOp::Sum, []);
    let mut budget = ar7_capped_budget_with_quantum(512 * 1024, 64);
    let initial = fine(&ticks, &values, &Tz::Utc);
    let mut forming =
        FormingBar::from_bars(initial, TimeFrame::Hour1, spec.clone(), &mut budget).unwrap();
    let mut companion = aggregate_period(forming.bars().unwrap(), &spec, TimeFrame::Hour1, &Tz::Utc)
        .unwrap()
        .try_clone_funded(&budget)
        .unwrap();
    // Reserve headroom so cloning the 64 KiB+ fine bars would exceed the cap,
    // while an in-place unique-tail resend plus companion row update fits.
    let headroom = 16 * 1024u64;
    let reserve_bytes = (budget.limit() - budget.report().reserved_bytes).saturating_sub(headroom);
    let ballast = budget
        .try_reserve(u128::from(reserve_bytes), "tight companion headroom")
        .unwrap();
    let resend = fine(&[(n - 1) as i64], &[10], &Tz::Utc);
    {
        let next = append(&mut forming, &resend, &Tz::Utc, &mut budget).unwrap();
        assert!(next.replaces_last());
        companion
            .append_in_window_funded(next.rows().unwrap(), 0, 0, &budget)
            .unwrap();
        next.land();
    }
    assert_eq!(forming.bars().unwrap().height(), n);
    assert_eq!(
        companion.columns()[0].as_i64().unwrap(),
        [(n - 1) as i64 + 10]
    );
    assert_ar7_cap_bounded(&budget);
    drop((ballast, companion, forming, resend, spec));
    assert_ar7_reclaimed(&budget, 1);
}

#[test]
fn foreign_ledger_cancellation_rolls_back_cross_ledger_charges() {
    let mut source = MemoryBudget::tracked_with_quantum(64);
    let mut forming = FormingBar::from_bars(
        fine(&[0, 1], &[3, 5], &Tz::Utc),
        TimeFrame::Sec1,
        AggSpec::ohlcv(),
        &mut source,
    )
    .unwrap();
    let source_before = source.report().reserved_bytes;
    assert!(source_before > 0);

    let mut serving = MemoryBudget::tracked_with_quantum(64);
    assert_eq!(serving.report().reserved_bytes, 0);
    let replacement = fine(&[1], &[9], &Tz::Utc);
    {
        let next = append(&mut forming, &replacement, &Tz::Utc, &mut serving).unwrap();
        assert!(next.replaces_last());
        assert_eq!(next.rows().unwrap().columns()[0].as_i64().unwrap(), [12]);
        assert!(serving.report().reserved_bytes >= source_before);
        drop(next);
    }
    assert_eq!(serving.report().reserved_bytes, 0);
    assert_eq!(source.report().reserved_bytes, source_before);
    assert_eq!(
        forming.bars().unwrap().columns()[0].as_i64().unwrap(),
        [3, 5]
    );

    {
        let next = append(&mut forming, &replacement, &Tz::Utc, &mut serving).unwrap();
        assert_eq!(next.rows().unwrap().columns()[0].as_i64().unwrap(), [12]);
        next.land();
    }
    assert!(serving.report().reserved_bytes > 0);
    assert_eq!(
        forming.bars().unwrap().columns()[0].as_i64().unwrap(),
        [3, 9]
    );
    drop((forming, replacement));
    assert_ar7_reclaimed(&source, 1);
    assert_ar7_reclaimed(&serving, 1);
}

fn live_distinct_bytes(forming: &FormingBar) -> u64 {
    let mut owners = Vec::new();
    forming.collect_owners(&mut owners).unwrap();
    owners.retain(|o| !o.excluded);
    owners.sort_unstable_by_key(|o| o.owner_id);
    owners.dedup_by_key(|o| o.owner_id);
    owners.iter().map(|o| o.chargeable_bytes).sum()
}

#[test]
fn can_tail_reallocation_does_not_pin_replaced_column_leases() {
    // Case 1: Utf8 column reallocates on a same-period can_tail append across ledgers.
    {
        let mut source = MemoryBudget::tracked_with_quantum(64);
        let spec = AggSpec::new(CombineOp::Sum, [("note".into(), CombineOp::Keep)]);
        let initial = DataFrame::new(
            vec!["volume".into(), "note".into()],
            vec![
                Column::i64(vec![1, 2]),
                Column::str(vec!["a".into(), "b".repeat(16_384)]),
            ],
            Some(
                Index::new(
                    Some("time".into()),
                    IndexKind::Datetime(vec![0, 1].into(), Tz::Utc),
                )
                .unwrap(),
            ),
        )
        .unwrap();
        let mut forming =
            FormingBar::from_bars(initial, TimeFrame::Day1, spec, &mut source).unwrap();
        assert!(
            source.report().reserved_bytes >= 16_384,
            "source must hold the initial 16 KiB Utf8 buffer (got {})",
            source.report().reserved_bytes
        );

        let mut serving = MemoryBudget::tracked_with_quantum(64);
        let next_bar = DataFrame::new(
            vec!["volume".into(), "note".into()],
            vec![
                Column::i64(vec![4]),
                Column::str(vec!["c".repeat(32_768)]),
            ],
            Some(
                Index::new(
                    Some("time".into()),
                    IndexKind::Datetime(vec![2].into(), Tz::Utc),
                )
                .unwrap(),
            ),
        )
        .unwrap();
        {
            let next = append(&mut forming, &next_bar, &Tz::Utc, &mut serving).unwrap();
            assert!(next.replaces_last());
            assert_eq!(next.rows().unwrap().columns()[0].as_i64().unwrap(), [7]);
            next.land();
        }
        drop(next_bar);

        // The replaced 16 KiB Utf8 buffer's lease must be evicted from `source`
        // and must NOT be pinned on `serving`.
        assert!(
            source.report().reserved_bytes < 4_096,
            "replaced Utf8 column lease remained pinned on source ({} bytes)",
            source.report().reserved_bytes
        );
        let live = live_distinct_bytes(&forming);
        assert!(
            serving.report().reserved_bytes <= live + 4_096,
            "serving reserved ({}) exceeds live post-land bytes ({live}) + 4096",
            serving.report().reserved_bytes
        );
        assert_eq!(forming.bars().unwrap().height(), 3);
        drop(forming);
        assert_ar7_reclaimed(&source, 1);
        assert_ar7_reclaimed(&serving, 1);
    }

    // Case 2: Exact-capacity i64 column + DatetimeIndex reallocate on can_tail append across ledgers.
    {
        let n = 2_048usize;
        let ticks: Vec<i64> = (0..n as i64).collect();
        let values: Vec<i64> = vec![1; n];
        let mut source = MemoryBudget::tracked_with_quantum(64);
        let mut forming = FormingBar::from_bars(
            fine(&ticks, &values, &Tz::Utc),
            TimeFrame::Day1,
            AggSpec::new(CombineOp::Sum, []),
            &mut source,
        )
        .unwrap();
        assert!(
            source.report().reserved_bytes >= 32_768,
            "source must hold initial 16 KiB i64 column + 16 KiB index (got {})",
            source.report().reserved_bytes
        );

        let mut serving = MemoryBudget::tracked_with_quantum(64);
        let next_bar = fine(&[n as i64], &[2], &Tz::Utc);
        {
            let next = append(&mut forming, &next_bar, &Tz::Utc, &mut serving).unwrap();
            assert!(next.replaces_last());
            assert_eq!(
                next.rows().unwrap().columns()[0].as_i64().unwrap(),
                [n as i64 + 2]
            );
            next.land();
        }
        drop(next_bar);

        assert!(
            source.report().reserved_bytes < 4_096,
            "replaced i64/index leases remained pinned on source ({} bytes)",
            source.report().reserved_bytes
        );
        let live = live_distinct_bytes(&forming);
        assert!(
            serving.report().reserved_bytes <= live + 4_096,
            "serving reserved ({}) exceeds live post-land bytes ({live}) + 4096",
            serving.report().reserved_bytes
        );
        assert_eq!(forming.bars().unwrap().height(), n + 1);
        drop(forming);
        assert_ar7_reclaimed(&source, 1);
        assert_ar7_reclaimed(&serving, 1);
    }
}
