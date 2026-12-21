//! RAII memory-reservation, streaming-budget, and index-bounds tests for
//! `FormingBar` and `Cumulator`.

mod support;

use support::forming_bar::{capture_batch, restore_raw_period};
use support::{
    ar7_capped_budget, ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded,
    assert_ar7_reclaimed,
};

use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame, Index, IndexKind, Tz, VolasError};
use volas_time::{AggSpec, CombineOp, Cumulator, FoldOutcome, FormingBar, FormingEdit, TimeFrame};

const SEC: i64 = 1_000_000_000;
const MIN: i64 = 60 * SEC;

fn utf8_capacity_floor(rows: usize, data_bytes: usize) -> u64 {
    ((rows + 1) * std::mem::size_of::<i64>() + data_bytes) as u64
}

fn i64_bars(ts: &[i64], vals: &[i64]) -> DataFrame {
    DataFrame::new(
        vec!["volume".into()],
        vec![Column::i64(vals.to_vec())],
        Some(Index::new(None, IndexKind::Datetime(ts.to_vec().into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

fn str_bars(ts: &[i64], vals: Vec<String>) -> DataFrame {
    DataFrame::new(
        vec!["label".into()],
        vec![Column::str(vals)],
        Some(Index::new(None, IndexKind::Datetime(ts.to_vec().into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

fn ohlcv_bars(ts: &[i64]) -> DataFrame {
    let n = ts.len();
    let vals = |base: f64| (0..n).map(|i| base + i as f64).collect::<Vec<f64>>();
    DataFrame::new(
        vec![
            "open".into(),
            "high".into(),
            "low".into(),
            "close".into(),
            "volume".into(),
        ],
        vec![
            Column::f64(vals(10.0)),
            Column::f64(vals(15.0)),
            Column::f64(vals(5.0)),
            Column::f64(vals(12.0)),
            Column::f64(vals(100.0)),
        ],
        Some(Index::new(None, IndexKind::Datetime(ts.to_vec().into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

#[test]
fn forming_bar_canceling_i64_sum_succeeds_across_all_paths() {
    let spec = AggSpec::new(CombineOp::Sum, []);
    let canceling = i64_bars(&[0, MIN, 2 * MIN], &[i64::MAX, 1, -1]);
    let mut budget = ar7_tracked_budget();

    let mut fb =
        FormingBar::from_bars(canceling.clone(), TimeFrame::Min5, spec.clone(), &mut budget)
            .expect("from_bars must not overflow on canceling i64 sum");
    assert_eq!(fb.bars().unwrap().height(), 3);

    let refolded = fb
        .refold(&mut budget)
        .expect("refold must not overflow on canceling i64 sum");
    assert_eq!(
        refolded.column("volume").unwrap().as_i64().unwrap(),
        &[i64::MAX]
    );

    let resend = i64_bars(&[2 * MIN], &[-2]);
    let FoldOutcome::Updated {
        row,
        replaced_last_fine,
    } = fb
        .fold_bar(&resend, 0, &mut budget)
        .expect("resend after canceling sum must succeed")
    else {
        panic!("expected same-period resend update");
    };
    assert!(replaced_last_fine);
    assert_eq!(
        row.column("volume").unwrap().as_i64().unwrap(),
        &[i64::MAX - 1]
    );

    let (frame, forming) = Cumulator::from_frame(&canceling, TimeFrame::Min5, spec.clone())
        .expect("from_frame must accept canceling i64 sum")
        .into_parts(&mut budget)
        .expect("into_parts must succeed on canceling i64 sum");
    assert_eq!(
        frame.column("volume").unwrap().as_i64().unwrap(),
        &[i64::MAX]
    );
    let mut forming = forming.expect("open forming bar must be returned");

    let FoldOutcome::Updated {
        row,
        replaced_last_fine,
    } = forming
        .fold_bar(&i64_bars(&[3 * MIN], &[0]), 0, &mut budget)
        .expect("fold_bar after into_parts must succeed")
    else {
        panic!("expected same-period update");
    };
    assert!(!replaced_last_fine);
    assert_eq!(row.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX]);

    let FoldOutcome::RolledOver { new_row, .. } = forming
        .fold_bar(&i64_bars(&[5 * MIN], &[42]), 0, &mut budget)
        .expect("rollover after canceling sum must succeed")
    else {
        panic!("expected rollover");
    };
    assert_eq!(new_row.column("volume").unwrap().as_i64().unwrap(), &[42]);

    let mut unseeded = FormingBar::from_bars(
        i64_bars(&[0], &[0]),
        TimeFrame::Min5,
        spec.clone(),
        &mut budget,
    )
    .unwrap();
    unseeded.follow(None, None, None, &mut budget).unwrap();
    assert!(unseeded.raw_bars_or_seed().is_none());
    let (rows, replaces) = capture_batch(&mut unseeded, &canceling, &Tz::Utc, None, &mut budget)
        .expect("Unseeded::fold_batch must not overflow on canceling same-period batch");
    assert!(!replaces);
    assert_eq!(rows.height(), 1);
    assert_eq!(rows.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX]);

    let mut open = FormingBar::from_bars(
        i64_bars(&[0], &[i64::MAX]),
        TimeFrame::Min5,
        spec,
        &mut budget,
    )
    .unwrap();
    let tail = i64_bars(&[MIN, 2 * MIN], &[1, -1]);
    let (rows, replaces) = capture_batch(&mut open, &tail, &Tz::Utc, None, &mut budget)
        .expect("Open::fold_batch must not overflow on canceling same-period tail");
    assert!(replaces);
    assert_eq!(rows.height(), 1);
    assert_eq!(rows.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX]);
}

#[test]
fn cumulator_streaming_methods_enforce_tight_memory_budget() {
    let spec = AggSpec::new(CombineOp::Replace, []);
    let two_periods = str_bars(&[0, MIN], vec!["a".repeat(4096), "b".repeat(4096)]);

    let mut cum = Cumulator::new(TimeFrame::Min1, spec);
    let mut tight = ar7_capped_budget(64);
    let err = cum
        .append(&two_periods, &mut tight)
        .expect_err("append must fail under 64B budget");
    assert!(
        matches!(err, volas_time::TimeError::Core(VolasError::Memory(_))),
        "{err:?}"
    );
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);
    assert!(cum.forming_bar().is_none());

    let mut generous = ar7_tracked_budget();
    cum.append(&two_periods, &mut generous).unwrap();

    let mut tight_last = ar7_capped_budget(0);
    let err = cum
        .last(&mut tight_last)
        .expect_err("last must fail under 0B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight_last.report().reserved_bytes, 0);
    assert!(tight_last.report().refusal_count >= 1);
    assert!(cum.last(&mut generous).unwrap().is_some());

    let mut tight_frame = ar7_capped_budget(256);
    let err = cum
        .frame(&mut tight_frame)
        .expect_err("frame must fail under 256B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight_frame.report().reserved_bytes, 0);
    assert!(tight_frame.report().refusal_count >= 1);
    assert_eq!(cum.frame(&mut generous).unwrap().height(), 2);

    let mut tight_into = ar7_capped_budget(256);
    let err = cum
        .into_frame(&mut tight_into)
        .expect_err("into_frame must fail under 256B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight_into.report().reserved_bytes, 0);
    assert!(tight_into.report().refusal_count >= 1);
}

#[test]
fn forming_bar_refold_rolls_back_budget_on_failure() {
    let spec = AggSpec::new(CombineOp::Replace, []);
    let bars = str_bars(&[0, MIN], vec!["a".repeat(4096), "b".repeat(4096)]);
    let mut source = ar7_tracked_budget();
    let mut fb = restore_raw_period(TimeFrame::Min5, spec, &bars, &mut source).unwrap();

    let baseline = 128_u64;
    let mut tight = ar7_capped_budget_with_quantum(baseline + 512, 64);
    let _tight_baseline = tight
        .try_reserve(u128::from(baseline), "baseline")
        .unwrap();
    let err = fb
        .refold(&mut tight)
        .expect_err("refold must fail under tight budget");
    assert!(
        matches!(err, volas_time::TimeError::Core(VolasError::Memory(_))),
        "{err:?}"
    );
    assert_eq!(tight.report().reserved_bytes, baseline);
    assert!(tight.report().refusal_count >= 1);
    assert_ar7_cap_bounded(&tight);

    let overflow_bars = i64_bars(&[0, MIN], &[i64::MAX, 1]);
    let overflow = Cumulator::from_frame_in_budget(
        &overflow_bars,
        TimeFrame::Min5,
        AggSpec::new(CombineOp::Sum, []),
        &mut source,
    )
    .unwrap();
    let mut overflow_fb = overflow
        .forming_bar()
        .unwrap()
        .try_clone(&mut source)
        .unwrap();
    let mut generous = MemoryBudget::tracked_with_quantum(64);
    let _generous_baseline = generous
        .try_reserve(u128::from(baseline), "baseline")
        .unwrap();
    let err = overflow_fb
        .refold(&mut generous)
        .expect_err("overflowing refold must return Overflow");
    assert!(
        matches!(err, volas_time::TimeError::Core(VolasError::Overflow(_))),
        "{err:?}"
    );
    assert_eq!(generous.report().reserved_bytes, baseline);
}

#[test]
fn forming_bar_out_of_bounds_row_returns_index_error() {
    let mut budget = ar7_tracked_budget();
    let seed = ohlcv_bars(&[0]);
    let mut fb =
        FormingBar::from_bars(seed.clone(), TimeFrame::Min5, AggSpec::ohlcv(), &mut budget)
            .unwrap();

    let err_fold = fb.fold_bar(&seed, 1, &mut budget).unwrap_err();
    assert!(
        matches!(err_fold, volas_time::TimeError::Core(VolasError::Index(_))),
        "expected VolasError::Index from fold_bar OOB, got {err_fold:?}"
    );
    let err_roll = fb.rollover(&seed, 5, &mut budget).unwrap_err();
    assert!(
        matches!(err_roll, volas_time::TimeError::Core(VolasError::Index(_))),
        "expected VolasError::Index from rollover OOB, got {err_roll:?}"
    );
    assert!(budget.report().reserved_bytes > 0);
    drop((fb, seed));
    assert_ar7_reclaimed(&budget, 1);
}

#[test]
fn detached_last_and_frame_hold_their_capacity_until_the_last_view() {
    let source = str_bars(&[0, MIN], vec!["early".repeat(1024), "late".repeat(1024)]);
    let mut budget = MemoryBudget::tracked_with_quantum(64);
    let cumulator = Cumulator::from_frame_in_budget(
        &source,
        TimeFrame::Min1,
        AggSpec::new(CombineOp::Replace, []),
        &mut budget,
    )
    .unwrap();
    drop(source);
    let baseline = budget.report().reserved_bytes;
    let last = cumulator.last(&mut budget).unwrap().unwrap();
    let one_snapshot = budget.report().reserved_bytes;
    assert!(one_snapshot > baseline);
    let second = cumulator.last(&mut budget).unwrap().unwrap();
    assert_eq!(
        budget.report().reserved_bytes - one_snapshot,
        one_snapshot - baseline
    );
    let full = cumulator.frame(&mut budget).unwrap();
    let last_view = last.columns()[0].clone();
    let full_view = full.columns()[0].clone();
    drop((last, second, full, cumulator));
    let expected_floor = utf8_capacity_floor(1, 4096) + utf8_capacity_floor(2, 5120 + 4096);
    assert!(budget.report().reserved_bytes >= expected_floor);
    assert_eq!(last_view.str_at(0).unwrap().len(), 4096);
    assert_eq!(full_view.str_at(0).unwrap().len(), 5120);
    drop((last_view, full_view));
    assert_ar7_reclaimed(&budget, expected_floor);
}

#[test]
fn returned_forming_row_keeps_storage_after_its_period_rolls_over() {
    let mut budget = ar7_tracked_budget();
    let mut forming = FormingBar::from_bars(
        str_bars(&[0], vec!["old".into()]),
        TimeFrame::Min1,
        AggSpec::new(CombineOp::Replace, []),
        &mut budget,
    )
    .unwrap();
    let FoldOutcome::Updated { row, .. } = forming
        .fold_bar(&str_bars(&[1], vec!["held".repeat(1024)]), 0, &mut budget)
        .unwrap()
    else {
        panic!("same-period append must return the forming row");
    };
    let view = row.columns()[0].clone();
    drop(row);
    let rolled = forming
        .rollover(&str_bars(&[MIN], vec!["new".into()]), 0, &mut budget)
        .unwrap();
    assert_eq!(rolled.columns()[0].str_at(0), Some("new"));
    drop((rolled, forming));
    let expected_floor = utf8_capacity_floor(1, 4096);
    assert!(budget.report().reserved_bytes >= expected_floor);
    assert_eq!(view.str_at(0).unwrap().len(), 4096);
    drop(view);
    assert_ar7_reclaimed(&budget, expected_floor);
}

#[test]
fn a_snapshot_refusal_with_a_second_holder_can_be_retried() {
    let mut budget = ar7_capped_budget_with_quantum(256 * 1024, 64);
    let source = str_bars(&[0, MIN], vec!["one".repeat(1024), "two".repeat(1024)]);
    let sibling = FormingBar::from_bars(
        str_bars(&[0], vec!["sibling".repeat(1024)]),
        TimeFrame::Min1,
        AggSpec::new(CombineOp::Keep, []),
        &mut budget,
    )
    .unwrap();
    let cumulator = Cumulator::from_frame_in_budget(
        &source,
        TimeFrame::Min1,
        AggSpec::new(CombineOp::Replace, []),
        &mut budget,
    )
    .unwrap();
    drop(source);
    let limit = budget.limit();
    let remaining = limit - budget.report().reserved_bytes;
    let filler = budget
        .try_reserve(u128::from(remaining), "held allocation")
        .unwrap();
    assert!(matches!(
        cumulator.frame(&mut budget),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(budget.report().reserved_bytes, limit);
    assert!(budget.report().refusal_count >= 1);
    assert_ar7_cap_bounded(&budget);
    assert_eq!(
        sibling.bars().unwrap().columns()[0].str_at(0).unwrap().len(),
        7168
    );
    drop(filler);
    let frame = cumulator.frame(&mut budget).unwrap();
    assert_eq!(frame.height(), 2);
    drop((frame, cumulator, sibling));
    assert_ar7_reclaimed(&budget, 1);
}

#[test]
fn foreign_budget_refusal_preserves_source_and_retry_uses_the_serving_budget() {
    let mut source = ar7_tracked_budget();
    let mut forming = FormingBar::from_bars(
        str_bars(&[0], vec!["old".repeat(4096)]),
        TimeFrame::Min5,
        AggSpec::new(CombineOp::Keep, []),
        &mut source,
    )
    .unwrap();
    let old_view = forming.bars().unwrap().columns()[0].clone();
    let source_bytes = source.report().reserved_bytes;
    let fine = str_bars(&[1], vec![String::new()]);
    let mut foreign = ar7_capped_budget(4096);
    assert!(matches!(
        forming.fold_bar(&fine, 0, &mut foreign),
        Err(volas_time::TimeError::Core(VolasError::Memory(_)))
    ));
    assert_eq!(foreign.report().reserved_bytes, 0);
    assert!(foreign.report().refusal_count >= 1);
    assert_eq!(source.report().reserved_bytes, source_bytes);
    assert_eq!(forming.last_ts(), Some(0));
    assert_eq!(old_view.str_at(0).unwrap().len(), 12_288);

    let mut foreign = ar7_tracked_budget();
    let row = forming
        .rollover(&str_bars(&[5 * MIN], vec!["next".into()]), 0, &mut foreign)
        .unwrap();
    assert_eq!(row.columns()[0].str_at(0), Some("next"));
    assert!(source.report().reserved_bytes >= utf8_capacity_floor(1, 12_288));
    assert!(foreign.report().reserved_bytes > 0);
    drop((forming, old_view, row));
    assert_ar7_reclaimed(&source, 1);
    assert_ar7_reclaimed(&foreign, 1);
}

#[test]
fn cumulator_snapshot_enforces_exact_buffer_layout_lower_bound() {
    let payload_a = "a".repeat(2048);
    let payload_b = "b".repeat(2048);
    let source = str_bars(&[0, MIN], vec![payload_a, payload_b]);
    let mut build_budget = ar7_tracked_budget();
    let cumulator = Cumulator::from_frame_in_budget(
        &source,
        TimeFrame::Min1,
        AggSpec::new(CombineOp::Replace, []),
        &mut build_budget,
    )
    .unwrap();
    drop(source);

    let min_snapshot =
        (2 * std::mem::size_of::<i64>()) as u64 + utf8_capacity_floor(2, 4096);
    let mut short = ar7_capped_budget(min_snapshot - 1);
    assert!(matches!(
        cumulator.frame(&mut short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.report().reserved_bytes, 0);
    assert!(short.report().refusal_count >= 1);

    let mut serve = ar7_tracked_budget();
    let frame = cumulator.frame(&mut serve).unwrap();
    assert_eq!(frame.height(), 2);
    let served = serve.report().reserved_bytes;
    assert!(served >= min_snapshot);
    drop(frame);
    // AR7 M13: dropping the serving snapshot releases `serve` immediately while
    // `cumulator` keeps its own backing holds on `build_budget`.
    assert_ar7_reclaimed(&serve, min_snapshot);
    assert!(build_budget.report().reserved_bytes > 0);
    drop(cumulator);
    assert_ar7_reclaimed(&build_budget, 1);
}

#[test]
fn forming_bar_try_clone_admits_checkpoint_and_multi_row_rollover_admits_seed() {
    let spec = AggSpec::new(CombineOp::Replace, []);
    let mut source = ar7_tracked_budget();
    let bars = str_bars(&[0, MIN], vec!["a".repeat(4096), "b".repeat(4096)]);
    let fb = FormingBar::from_bars(bars, TimeFrame::Min5, spec.clone(), &mut source).unwrap();

    // Cloning onto a foreign budget admits both current and checkpoint text payloads.
    let mut foreign = ar7_tracked_budget();
    let cloned = fb.try_clone(&mut foreign).unwrap();
    let foreign_reserved = foreign.report().reserved_bytes;
    let utf8_min = utf8_capacity_floor(1, 4096) + 8192;
    assert!(foreign_reserved >= utf8_min);
    drop(cloned);
    // AR7 M13: dropping the cross-ledger clone releases `foreign` to 0 immediately
    // while `fb` stays live on `source`.
    assert_ar7_reclaimed(&foreign, utf8_min);
    assert!(source.report().reserved_bytes > 0);
    drop(fb);
    assert_ar7_reclaimed(&source, 1);

    // Multi-row new-period append accounts for both run copy and checkpoint seed bytes.
    let mut open_budget = ar7_tracked_budget();
    let mut open = FormingBar::from_bars(
        str_bars(&[0], vec!["x".into()]),
        TimeFrame::Min5,
        spec,
        &mut open_budget,
    )
    .unwrap();
    let multi_row_next = str_bars(
        &[5 * MIN, 6 * MIN],
        vec!["p".repeat(4096), "q".repeat(4096)],
    );
    let mut tight = ar7_capped_budget(9000);
    let err = capture_batch(&mut open, &multi_row_next, &Tz::Utc, None, &mut tight).unwrap_err();
    assert!(
        matches!(err, volas_time::TimeError::Core(VolasError::Memory(_))),
        "{err:?}"
    );
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);
}

#[test]
fn held_pre_reserve_single_funds_cumulation_and_checkpoint_advance_without_leak() {
    let spec = AggSpec::new(CombineOp::Replace, []);
    let input = str_bars(
        &[0, MIN, 2 * MIN, 2 * MIN + SEC],
        vec![
            "a".repeat(2048),
            "b".repeat(2048),
            "c".repeat(2048),
            "d".repeat(2048),
        ],
    );

    // Measure peak required by Cumulator::from_frame_in_budget under a tracked ledger.
    let mut probe_budget = MemoryBudget::tracked_with_quantum(64);
    let probe = Cumulator::from_frame_in_budget(
        &input,
        TimeFrame::Min1,
        spec.clone(),
        &mut probe_budget,
    )
    .unwrap();
    let peak = probe_budget.report().peak_reserved_bytes;
    drop(probe);
    assert_ar7_reclaimed(&probe_budget, 1);

    // Under a cap equal to the measured peak, execution must succeed without double-charging.
    let mut exact_budget = ar7_capped_budget_with_quantum(peak, 64);
    let cum = Cumulator::from_frame_in_budget(
        &input,
        TimeFrame::Min1,
        spec.clone(),
        &mut exact_budget,
    )
    .expect("exact-peak cap must succeed without double-charging");
    assert_ar7_cap_bounded(&exact_budget);
    drop(cum);
    assert_ar7_reclaimed(&exact_budget, 1);

    // Under a cap well below the peak, execution must refuse and reclaim to zero.
    let mut tight_budget = ar7_capped_budget_with_quantum(peak.saturating_sub(512), 64);
    let err = Cumulator::from_frame_in_budget(
        &input,
        TimeFrame::Min1,
        spec.clone(),
        &mut tight_budget,
    )
    .err()
    .expect("sub-peak cap must refuse");
    assert!(
        matches!(err, volas_time::TimeError::Core(VolasError::Memory(_))),
        "{err:?}"
    );
    assert_eq!(tight_budget.report().reserved_bytes, 0);
    assert!(tight_budget.report().refusal_count >= 1);

    // Same peak + rollback verification for CheckpointFold::advance via fold_bar.
    let mut adv_probe_budget = MemoryBudget::tracked_with_quantum(64);
    let mut fb_probe = FormingBar::from_bars(
        str_bars(&[0], vec!["seed".repeat(512)]),
        TimeFrame::Min5,
        spec.clone(),
        &mut adv_probe_budget,
    )
    .unwrap();
    adv_probe_budget.reset_peak();
    let next_bar = str_bars(&[SEC], vec!["next".repeat(1024)]);
    let _ = fb_probe.fold_bar(&next_bar, 0, &mut adv_probe_budget).unwrap();
    let advance_peak = adv_probe_budget.report().peak_reserved_bytes;
    drop(fb_probe);
    assert_ar7_reclaimed(&adv_probe_budget, 1);

    let mut adv_exact_budget = ar7_capped_budget_with_quantum(advance_peak, 64);
    let mut fb_exact = FormingBar::from_bars(
        str_bars(&[0], vec!["seed".repeat(512)]),
        TimeFrame::Min5,
        spec,
        &mut adv_exact_budget,
    )
    .unwrap();
    let outcome = fb_exact
        .fold_bar(&next_bar, 0, &mut adv_exact_budget)
        .expect("exact-peak cap must succeed for checkpoint advance");
    assert!(matches!(
        outcome,
        FoldOutcome::Updated {
            replaced_last_fine: false,
            ..
        }
    ));
    assert_ar7_cap_bounded(&adv_exact_budget);
    drop((outcome, fb_exact));
    assert_ar7_reclaimed(&adv_exact_budget, 1);
}

#[test]
fn forming_bar_type_empty_display_uses_caller_budget() {
    let empty_raw = DataFrame::new(
        vec!["n".into()],
        vec![Column::i64(Vec::new())],
        Some(Index::new(None, IndexKind::Datetime(Vec::new().into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let spec = AggSpec::new(CombineOp::Count, []);
    let mut setup = ar7_tracked_budget();
    let cum = Cumulator::from_frame_in_budget(&empty_raw, TimeFrame::Min5, spec, &mut setup)
        .unwrap();
    let forming = cum.forming_bar().unwrap();

    // Under a 0-byte caller budget, retyping an empty display must fail closed instead of
    // silently minting a private budget.
    let mut display = empty_raw.clone();
    let mut tight = ar7_capped_budget(0);
    assert!(matches!(
        forming.type_empty_display(&mut display, &mut tight),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);

    // Under a tracked caller budget, retyping succeeds and charges the caller's ledger.
    let mut budget = ar7_tracked_budget();
    forming.type_empty_display(&mut display, &mut budget).unwrap();
    assert!(budget.report().peak_reserved_bytes > 0);
    drop(display);
    assert_ar7_reclaimed(&budget, 1);
}

#[test]
fn shared_ledger_second_budget_cannot_steal_headroom_between_admission_and_execution() {
    let payload_len = 65_536;
    let spec = AggSpec::new(CombineOp::Replace, []);
    let make_bar = |ts: i64, vol: i64, txt: String| {
        DataFrame::new(
            vec!["vol".into(), "txt".into()],
            vec![Column::i64(vec![vol]), Column::str(vec![txt])],
            Some(Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap()),
        )
        .unwrap()
    };

    let make_seed = || make_bar(0, 1, String::new());
    let next_period = make_bar(5 * MIN, 2, "a".repeat(payload_len));
    let same_period = make_bar(SEC, 3, "b".repeat(payload_len));

    // 1. New-period stage_append:
    //    check_integer fires after column 0 ("vol") and before column 1 ("txt") and checkpoint seed.
    let mut probe_budget = MemoryBudget::tracked_with_quantum(64);
    let mut probe_fb =
        FormingBar::from_bars(make_seed(), TimeFrame::Min5, spec.clone(), &mut probe_budget)
            .unwrap();
    probe_budget.reset_peak();
    probe_fb
        .prepare(
            FormingEdit::Append {
                fine: &next_period,
                tz: &Tz::Utc,
                index_name: None,
            },
            |_, _| Ok(()),
            &mut probe_budget,
        )
        .unwrap()
        .land();
    let stage_peak = probe_budget.report().peak_reserved_bytes;
    drop(probe_fb);
    assert_ar7_reclaimed(&probe_budget, 1);

    let mut budget_a = ar7_capped_budget_with_quantum(stage_peak, 64);
    let budget_b = budget_a.clone();
    let mut fb =
        FormingBar::from_bars(make_seed(), TimeFrame::Min5, spec.clone(), &mut budget_a).unwrap();
    let mut interleaved = false;
    let transition = fb
        .prepare(
            FormingEdit::Append {
                fine: &next_period,
                tz: &Tz::Utc,
                index_name: None,
            },
            |name, _| {
                if name == "vol" {
                    interleaved = true;
                    let stolen = budget_b.try_reserve(payload_len as u128, "competing budget");
                    assert!(
                        matches!(stolen, Err(VolasError::Memory(_))),
                        "second budget on shared ledger must not steal funded headroom before execution"
                    );
                }
                Ok(())
            },
            &mut budget_a,
        )
        .expect("stage_append must spend its funded reservation without losing headroom");
    assert!(interleaved, "check_integer callback must execute mid-operation");
    transition.land();
    assert_eq!(
        fb.bars().unwrap().column("txt").unwrap().str_at(0).unwrap().len(),
        payload_len
    );
    assert_ar7_cap_bounded(&budget_a);
    drop(fb);
    assert_ar7_reclaimed(&budget_a, 1);

    // 2. Same-period CheckpointFold::advance:
    //    check_integer fires after build_branch and before allocating the UTF-8 output cell.
    let mut adv_probe_budget = MemoryBudget::tracked_with_quantum(64);
    let mut adv_probe_fb = FormingBar::from_bars(
        make_seed(),
        TimeFrame::Min5,
        spec.clone(),
        &mut adv_probe_budget,
    )
    .unwrap();
    adv_probe_budget.reset_peak();
    adv_probe_fb
        .prepare(
            FormingEdit::Append {
                fine: &same_period,
                tz: &Tz::Utc,
                index_name: None,
            },
            |_, _| Ok(()),
            &mut adv_probe_budget,
        )
        .unwrap()
        .land();
    let advance_peak = adv_probe_budget.report().peak_reserved_bytes;
    drop(adv_probe_fb);
    assert_ar7_reclaimed(&adv_probe_budget, 1);

    let mut adv_budget_a = ar7_capped_budget_with_quantum(advance_peak, 64);
    let adv_budget_b = adv_budget_a.clone();
    let mut adv_fb =
        FormingBar::from_bars(make_seed(), TimeFrame::Min5, spec, &mut adv_budget_a).unwrap();
    let mut adv_interleaved = false;
    let adv_transition = adv_fb
        .prepare(
            FormingEdit::Append {
                fine: &same_period,
                tz: &Tz::Utc,
                index_name: None,
            },
            |name, _| {
                if name == "vol" {
                    adv_interleaved = true;
                    let stolen =
                        adv_budget_b.try_reserve(payload_len as u128, "competing budget");
                    assert!(
                        matches!(stolen, Err(VolasError::Memory(_))),
                        "second budget on shared ledger must not steal held UTF-8 cell headroom"
                    );
                }
                Ok(())
            },
            &mut adv_budget_a,
        )
        .expect("CheckpointFold::advance must retain its held capability across phases");
    assert!(adv_interleaved, "check_integer callback must execute mid-advance");
    adv_transition.land();
    assert_eq!(adv_fb.bars().unwrap().height(), 2);
    assert_eq!(
        adv_fb
            .bars()
            .unwrap()
            .column("txt")
            .unwrap()
            .str_at(1)
            .unwrap()
            .len(),
        payload_len
    );
    assert_ar7_cap_bounded(&adv_budget_a);
    drop(adv_fb);
    assert_ar7_reclaimed(&adv_budget_a, 1);
}
