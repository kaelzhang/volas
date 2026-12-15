use super::tests::capture_checked;
use volas_core::{
    column::fold::ColumnFold,
    materialization::state::share_bytes,
    Column, CombineOp, DType, DataFrame, Index, IndexKind, MemoryBudget, ReductionOptions, Tz,
    VolasError,
};

use super::{FoldOutcome, FormingBar, FormingState};
use crate::{Agg, AggSpec, TimeFrame};

const HOUR_NS: i64 = 3_600_000_000_000;
const MIN_NS: i64 = 60_000_000_000;

fn make_bar(ts: i64, vol: f64, tag: &str, first_tag: &str) -> DataFrame {
    DataFrame::new(
        vec!["volume".into(), "tag".into(), "first_tag".into()],
        vec![
            Column::f64(vec![vol]),
            Column::str(vec![tag.into()]),
            Column::str(vec![first_tag.into()]),
        ],
        Some(Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

fn make_spec() -> AggSpec {
    let mut spec = AggSpec::new(Agg::Last, []);
    spec.set("volume", Agg::Sum);
    spec.set("tag", Agg::Last);
    spec.set("first_tag", Agg::First);
    spec
}

#[test]
fn fold_batch_into_tight_budget_failure_leaves_target_bar_and_budget_unchanged() {
    let spec = make_spec();
    let mut fb = FormingBar::from_bars(
        make_bar(0, 10.0, &"a".repeat(256), &"f".repeat(256)),
        TimeFrame::Hour1,
        spec,
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    // Append once so fixed columns in `fb.bars` acquire spare capacity.
    fb.fold_bar(
        &make_bar(MIN_NS, 5.0, &"b".repeat(256), &"g".repeat(256)),
        0,
        &mut MemoryBudget::host_default(),
    )
    .unwrap();

    let incoming = make_bar(2 * MIN_NS, 7.0, &"c".repeat(4096), &"h".repeat(4096));

    // Measure exact bytes charged by fold_batch_into alone.
    let mut probe_budget = MemoryBudget::host_default();
    let mut probe_fb = fb.try_clone(&mut probe_budget).unwrap();
    let (_rows, _) = capture_checked(&mut probe_fb, &incoming, &Tz::Utc, None, &mut probe_budget, |_, _| Ok(()))
        .unwrap();
    let fold_only = probe_budget.committed();

    // Pre-seed budget with a non-zero baseline and strictly less than the final
    // forming-bar reservation required after folding `incoming` (emitted rows are
    // transient peak only; persistent reservation equals final retained bytes).
    let baseline = 128_u128;
    let cap = (baseline + fold_only.saturating_sub(1)) as u64;
    let mut tight = MemoryBudget::with_cap(Some(cap));
    {
        let mut s = tight.scope();
        s.charge_persistent(1, baseline, "baseline").unwrap();
        s.commit();
    }

    let before_bars = fb.bars().unwrap().try_clone().unwrap();
    let before_key = fb.open_key();
    let before_last_ts = fb.last_ts();
    let mut target: Vec<DataFrame> = vec![make_bar(0, 15.0, "seed", "seed")];
    let target_before = target[0].try_clone().unwrap();

    let err = fb
        .fold_batch_into(
            &mut target,
            &incoming,
            &Tz::Utc,
            None,
            &mut tight,
            |_, _, _| Ok(()),
            |t, rows, _, _| {
                // Irreversible mutation of target if publish were reached.
                t.push(rows.try_clone().unwrap());
                Ok(())
            },
            |e| e,
        )
        .expect_err("tight budget must fail at persistent charge before publish");

    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(target.len(), 1, "target must not be mutated on persistent charge failure");
    assert!(target[0].equals(&target_before));
    assert_eq!(fb.open_key(), before_key);
    assert_eq!(fb.last_ts(), before_last_ts);
    assert!(fb.bars().unwrap().equals(&before_bars));
    assert_eq!(
        tight.committed(),
        baseline,
        "budget.committed() must be bit-identical after failure"
    );
}

#[test]
fn fold_batch_into_same_period_batch_commits_exact_final_retained_bytes() {
    let spec = make_spec();
    let mut fb = FormingBar::from_admitted(TimeFrame::Hour1, spec, FormingState::Unseeded);

    let n = 40_i64;
    let mut batch = make_bar(MIN_NS, 1.0, &"m".repeat(4096), &"k".repeat(1024));
    for i in 1..n {
        batch
            .append(&make_bar(
                MIN_NS * (i + 1),
                1.0 + i as f64,
                &"m".repeat(4096),
                &"k".repeat(1024),
            ))
            .unwrap();
    }

    let mut budget = MemoryBudget::host_default();
    let mut target = 0usize;
    fb.fold_batch_into(
        &mut target,
        &batch,
        &Tz::Utc,
        None,
        &mut budget,
        |_, _, _| Ok(()),
        |t, rows, _, _| {
            *t += rows.height();
            Ok(())
        },
        |e| e,
    )
    .unwrap();
    assert_eq!(target, 1);
    assert_eq!(
        budget.committed(),
        fb.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap(),
        "same-period batch must leave committed() equal to final retained_bytes (not O(N) intermediates)"
    );

    // A second same-period batch on the same budget must telescope to the exact final retained_bytes.
    let mut second_batch = make_bar(MIN_NS * (n + 1), 1.0, &"p".repeat(4096), &"q".repeat(1024));
    for i in 1..10_i64 {
        second_batch
            .append(&make_bar(
                MIN_NS * (n + 1 + i),
                1.0 + i as f64,
                &"p".repeat(4096),
                &"q".repeat(1024),
            ))
            .unwrap();
    }
    fb.fold_batch_into(
        &mut target,
        &second_batch,
        &Tz::Utc,
        None,
        &mut budget,
        |_, _, _| Ok(()),
        |t, rows, _, _| {
            *t += rows.height();
            Ok(())
        },
        |e| e,
    )
    .unwrap();
    assert_eq!(
        budget.committed(),
        fb.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap(),
        "subsequent same-period batch on the same budget must telescope to final retained_bytes"
    );
}

#[test]
fn retained_bytes_matches_direct_measurement_after_rollover_and_update() {
    let spec = make_spec();
    let mut fb = FormingBar::from_bars(
        make_bar(0, 1.0, &"a".repeat(512), &"b".repeat(512)),
        TimeFrame::Hour1,
        spec,
        &mut MemoryBudget::host_default(),
    )
    .unwrap();

    // Roll over to hour 1 with a 2 KiB tag and 1 KiB first_tag, then update in hour 1 with a 3 KiB tag.
    let mut batch = make_bar(HOUR_NS, 10.0, &"x".repeat(2048), &"f".repeat(1024));
    batch
        .append(&make_bar(
            HOUR_NS + MIN_NS,
            20.0,
            &"y".repeat(3072),
            &"ignored".repeat(100),
        ))
        .unwrap();

    let mut budget = MemoryBudget::host_default();
    let mut target = 0usize;
    fb.fold_batch_into(
        &mut target,
        &batch,
        &Tz::Utc,
        None,
        &mut budget,
        |_, _, _| Ok(()),
        |t, rows, _, _| {
            *t += rows.height();
            Ok(())
        },
        |e| e,
    )
    .unwrap();

    // Directly measure every retained component of `fb`.
    let mut probe = MemoryBudget::host_default();
    let _ = ColumnFold::<()>::new(
        DType::F64,
        CombineOp::Sum,
        ReductionOptions::default(),
        &mut probe,
    )
    .unwrap();
    let sum_acc_bytes = probe.committed();
    assert!(sum_acc_bytes > 0);

    let FormingState::Open {
        bars,
        aggregate: Some(agg),
        ..
    } = &fb.state
    else {
        panic!("expected Open state with RunningAggregate");
    };

    let bars_bytes = DataFrame::allocated_storage_bytes_in_budget(
        bars.columns(), Some(bars.index()), &mut budget,
    ).unwrap();
    let current_bytes = DataFrame::allocated_storage_bytes_in_budget(
        agg.current().columns(), Some(agg.current().index()), &mut budget,
    ).unwrap();
    let ops_bytes = (bars.width() as u128) * (std::mem::size_of::<(usize, usize, CombineOp)>() as u128);
    // Checkpoint has 2 branches (current + previous), each with 1 float Sum accumulator (Box<SliceSum>),
    // plus 3 distinct FoldText strings:
    // - tag in previous: 2048 bytes
    // - tag in current: 3072 bytes
    // - first_tag shared between previous and current: 1024 bytes (counted once!)
    // The branch carries one fold state and an optional retained text owner per field.
    use volas_core::materialization::state::StateShare;
    type Text = StateShare<String>;
    type Entry = (ColumnFold<Text>, Option<Text>);
    let branch = (bars.width() * size_of::<Entry>() + share_bytes::<Vec<Entry>>()) as u128;
    let directory = (bars.width() * size_of::<(DType, CombineOp)>()
        + share_bytes::<Vec<(DType, CombineOp)>>()) as u128;
    let expected_checkpoint = 2 * branch + directory
        + 2 * sum_acc_bytes
        + (2048 + 3072 + 1024)
        + 3 * (share_bytes::<String>() as u128);
    let expected_total = bars_bytes + current_bytes + ops_bytes + expected_checkpoint;

    assert_eq!(
        fb.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap(),
        expected_total,
        "retained_bytes must equal direct measurement: bars ({bars_bytes}) + current ({current_bytes}) + ops ({ops_bytes}) + checkpoint ({expected_checkpoint})",
    );
    assert_eq!(
        budget.committed(),
        fb.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap(),
        "rollover + update must commit exact retained_bytes"
    );
    // The preserved prefix contains the first 10.0 bar. A resend replaces
    // the final 20.0 contribution with 7.0 and keeps the original first tag.
    let revised = fb.fold_bar(
        &make_bar(HOUR_NS + MIN_NS, 7.0, "revision", "ignored"),
        0, &mut budget,
    ).unwrap();
    let FoldOutcome::Updated { row, replaced_last_fine: true } = revised else {
        panic!("expected a same-period resend");
    };
    assert_eq!(row.column("volume").unwrap().as_f64().unwrap(), [17.0]);
    assert_eq!(row.column("first_tag").unwrap().str_at(0), Some(&*"f".repeat(1024)));
}

#[test]
fn forming_bar_ten_thousand_updates_on_capped_budget_track_retained_bytes() {
    let spec = make_spec();
    let mut budget = MemoryBudget::with_cap(Some(1024 * 1024));
    let mut fb = FormingBar::from_bars(
        make_bar(0, 1.0, "init", "first"),
        TimeFrame::Hour1,
        spec,
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.committed(), fb.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap());

    let mut max_committed = budget.committed();
    for step in 1_i64..=10_000 {
        // 10 updates per hour across 1,000 periods (exercising both fold_bar updates and rollovers).
        let period = step / 10;
        let offset = (step % 10) * MIN_NS;
        let bar = make_bar(period * HOUR_NS + offset, step as f64, "tag_val", "first_val");
        fb.fold_bar(&bar, 0, &mut budget)
            .unwrap_or_else(|e| panic!("step {step} failed under 1 MiB budget (committed={}): {e:?}", budget.committed()));
        assert_eq!(
            budget.committed(),
            fb.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap(),
            "step {step}: committed() must equal retained_bytes()"
        );
        max_committed = max_committed.max(budget.committed());
    }
    assert!(
        max_committed <= 64 * 1024,
        "10_000 updates across 10-bar periods should stay well under 64 KiB, peaked at {max_committed}"
    );
}

#[test]
fn replacing_the_latest_tick_keeps_one_layout_and_two_funded_branches() {
    use volas_core::materialization::state::StateShare;

    // Two columns plus their datetime index, all with independently prepared
    // four-word capacities. Integer Count owns no heap behind its state.
    const CAPACITY: usize = 4;
    let seed = DataFrame::new(
        vec!["left".into(), "right".into()],
        (0..2).map(|_| {
            let mut words = Vec::with_capacity(CAPACITY);
            words.extend([1_i64, 2]);
            Column::i64(words)
        }).collect(),
        Some(Index::new(None, IndexKind::Datetime({
            let mut labels = Vec::with_capacity(CAPACITY);
            labels.extend([0_i64, 1]);
            labels.into()
        }, Tz::Utc)).unwrap()),
    ).unwrap();
    let revision = DataFrame::new(
        vec!["left".into(), "right".into()],
        vec![Column::i64(vec![6]), Column::i64(vec![7])],
        Some(Index::new(None, IndexKind::Datetime(vec![1].into(), Tz::Utc)).unwrap()),
    ).unwrap();

    type Text = StateShare<String>;
    type Entry = (ColumnFold<Text>, Option<Text>);
    type Layout = (DType, CombineOp);
    let directory = 2 * size_of::<Layout>() + share_bytes::<Vec<Layout>>();
    let branches = 2 * (2 * size_of::<Entry>() + share_bytes::<Vec<Entry>>());
    let operations = 2 * size_of::<(usize, usize, CombineOp)>();
    let payload = (3 * CAPACITY + 3) * size_of::<i64>();
    let expected = (directory + branches + operations + payload) as u128;

    let mut budget = MemoryBudget::host_default();
    let mut forming = FormingBar::from_bars(
        seed, TimeFrame::Min1, AggSpec::new(Agg::Count, []), &mut budget,
    ).unwrap();
    assert_eq!(forming.reservation_bytes(), expected);
    let FoldOutcome::Updated { row, replaced_last_fine: true } =
        forming.fold_bar(&revision, 0, &mut budget).unwrap()
    else { panic!("expected a same-period resend"); };
    assert_eq!(row.columns()[0].as_i64().unwrap(), [2]);
    assert_eq!(row.columns()[1].as_i64().unwrap(), [2]);
    assert_eq!(forming.bars().unwrap().columns()[0].as_i64().unwrap(), [1, 6]);
    assert_eq!(forming.bars().unwrap().columns()[1].as_i64().unwrap(), [1, 7]);
    assert_eq!(forming.last_ts(), Some(1));
    assert_eq!(budget.committed(), expected);
    drop(forming);
    assert_eq!(budget.committed(), 0);
}
