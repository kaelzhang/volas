//! RAII memory-reservation, streaming-budget, and index-bounds tests for
//! `FormingBar` and `Cumulator`.

#[path = "../../test-support/prod_source.rs"]
mod prod_source;

use std::fs;
use std::path::Path;

use volas_core::materialization::MemoryReservation;
use volas_core::{Column, DataFrame, Index, IndexKind, MemoryBudget, SliceMode, Tz, VolasError};
use volas_time::{Agg, AggSpec, Cumulator, FoldOutcome, FormingBar, TimeFrame};

const SEC: i64 = 1_000_000_000;
const MIN: i64 = 60 * SEC;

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
    let spec = AggSpec::new(Agg::Sum, []);
    let canceling = i64_bars(&[0, MIN, 2 * MIN], &[i64::MAX, 1, -1]);
    let mut budget = MemoryBudget::host_default();

    let mut fb =
        FormingBar::from_bars(canceling.clone(), TimeFrame::Min5, spec.clone(), &mut budget)
            .expect("from_bars must not overflow on canceling i64 sum");
    assert_eq!(fb.bars().unwrap().height(), 3);

    let refolded = fb
        .refold(&mut budget)
        .expect("refold must not overflow on canceling i64 sum");
    assert_eq!(refolded.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX]);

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
    assert_eq!(row.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX - 1]);

    let (frame, forming) = Cumulator::from_frame(&canceling, TimeFrame::Min5, spec.clone())
        .expect("from_frame must accept canceling i64 sum")
        .into_parts(&mut budget)
        .expect("into_parts must succeed on canceling i64 sum");
    assert_eq!(frame.column("volume").unwrap().as_i64().unwrap(), &[i64::MAX]);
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
        i64_bars(&[0], &[0]), TimeFrame::Min5, spec.clone(), &mut budget,
    ).unwrap();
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
    let spec = AggSpec::new(Agg::Last, []);
    let two_periods = str_bars(&[0, MIN], vec!["a".repeat(4096), "b".repeat(4096)]);

    let mut cum = Cumulator::new(TimeFrame::Min1, spec);
    let mut tight = MemoryBudget::with_cap(Some(64));
    let err = cum
        .append(&two_periods, &mut tight)
        .expect_err("append must fail under 64B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight.committed(), 0);
    assert!(cum.forming_bar().is_none());

    let mut generous = MemoryBudget::host_default();
    cum.append(&two_periods, &mut generous).unwrap();

    let mut tight_last = MemoryBudget::with_cap(Some(0));
    let err = cum
        .last(&mut tight_last)
        .expect_err("last must fail under 0B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight_last.committed(), 0);
    assert!(cum.last(&mut generous).unwrap().is_some());

    let mut tight_frame = MemoryBudget::with_cap(Some(256));
    let err = cum
        .frame(&mut tight_frame)
        .expect_err("frame must fail under 256B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight_frame.committed(), 0);
    assert_eq!(cum.frame(&mut generous).unwrap().height(), 2);

    let mut tight_into = MemoryBudget::with_cap(Some(256));
    let err = cum
        .into_frame(&mut tight_into)
        .expect_err("into_frame must fail under 256B budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight_into.committed(), 0);
}

#[test]
fn forming_bar_refold_rolls_back_budget_on_failure() {
    let spec = AggSpec::new(Agg::Last, []);
    let bars = str_bars(&[0, MIN], vec!["a".repeat(4096), "b".repeat(4096)]);
    let mut source = MemoryBudget::host_default();
    let mut fb = restore_raw_period(TimeFrame::Min5, spec, &bars, &mut source).unwrap();

    let baseline = 128_u128;
    let mut tight = MemoryBudget::with_cap(Some((baseline + 512) as u64));
    {
        let mut s = tight.scope();
        s.charge_persistent(1, baseline, "baseline").unwrap();
        s.commit();
    }
    let err = fb
        .refold(&mut tight)
        .expect_err("refold must fail under tight budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(tight.committed(), baseline);

    let overflow_bars = i64_bars(&[0, MIN], &[i64::MAX, 1]);
    let mut overflow_fb = restore_raw_period(
        TimeFrame::Min5,
        AggSpec::new(Agg::Sum, []),
        &overflow_bars,
        &mut source,
    )
    .unwrap();
    let mut generous = MemoryBudget::host_default();
    {
        let mut s = generous.scope();
        s.charge_persistent(1, baseline, "baseline").unwrap();
        s.commit();
    }
    let err = overflow_fb
        .refold(&mut generous)
        .expect_err("overflowing refold must return Overflow");
    assert!(matches!(err, VolasError::Overflow(_)), "{err:?}");
    assert_eq!(generous.committed(), baseline);
}

#[test]
fn forming_bar_out_of_bounds_row_returns_index_error() {
    let mut budget = MemoryBudget::host_default();
    let seed = ohlcv_bars(&[0]);
    let mut fb = FormingBar::from_bars(seed.clone(), TimeFrame::Min5, AggSpec::ohlcv(), &mut budget).unwrap();

    let err_fold = fb.fold_bar(&seed, 1, &mut budget).unwrap_err();
    assert!(
        matches!(err_fold, VolasError::Index(_)),
        "expected VolasError::Index from fold_bar OOB, got {err_fold:?}"
    );
    let err_roll = fb.rollover(&seed, 5, &mut budget).unwrap_err();
    assert!(
        matches!(err_roll, VolasError::Index(_)),
        "expected VolasError::Index from rollover OOB, got {err_roll:?}"
    );
    assert_eq!(budget.committed(), fb.retained_bytes());
    drop(fb);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn forming_bar_shared_budget_across_all_streaming_entries_and_drop_refund() {
    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    let spec = AggSpec::ohlcv();

    let mut fb_single = FormingBar::from_bars(ohlcv_bars(&[0]), TimeFrame::Min1, spec.clone(), &mut budget).unwrap();
    let mut fb_batch = FormingBar::from_bars(ohlcv_bars(&[0]), TimeFrame::Min1, spec.clone(), &mut budget).unwrap();
    let mut fb_into = FormingBar::from_bars(ohlcv_bars(&[0]), TimeFrame::Min1, spec.clone(), &mut budget).unwrap();

    let check_sum = |b: &MemoryBudget, a: &FormingBar, c: &FormingBar, d: &FormingBar| {
        let sum = a.reservation_bytes() + c.reservation_bytes() + d.reservation_bytes();
        assert_eq!(b.committed(), sum);
        assert_eq!(a.reservation_bytes(), a.retained_bytes());
        assert_eq!(c.reservation_bytes(), c.retained_bytes());
        assert_eq!(d.reservation_bytes(), d.retained_bytes());
    };
    check_sum(&budget, &fb_single, &fb_batch, &fb_into);

    // 500 steps across periods via fold_bar, fold_batch (3 rows/step), and fold_batch_into.
    for step in 1..=500_i64 {
        let t = step * 20 * SEC;
        fb_single.fold_bar(&ohlcv_bars(&[t]), 0, &mut budget).unwrap();
        let batch = ohlcv_bars(&[t, t + 5 * SEC, t + 10 * SEC]);
        let _ = capture_batch(&mut fb_batch, &batch, &Tz::Utc, None, &mut budget).unwrap();
        let mut published = 0usize;
        fb_into
            .fold_batch_into(
                &mut published,
                &batch,
                &Tz::Utc,
                None,
                &mut budget,
                |_, _, _| Ok(()),
                |n, rows, _, _| {
                    *n += rows.height();
                    Ok(())
                },
                |e| e,
            )
            .unwrap();
        assert!(published > 0);
        check_sum(&budget, &fb_single, &fb_batch, &fb_into);
    }

    // projected shares budget conservatively and refunds on drop.
    let row = fb_single.refold(&mut budget).unwrap();
    let subset = row.select(&["close".into(), "volume".into()]).unwrap();
    let projected = fb_single.projected(&subset, &mut budget).unwrap();
    assert_eq!(
        budget.committed(),
        fb_single.retained_bytes() + fb_batch.retained_bytes() + fb_into.retained_bytes() + projected.retained_bytes()
    );
    drop(projected);
    check_sum(&budget, &fb_single, &fb_batch, &fb_into);

    // follow transitions: Open -> EmptySeed -> Unseeded -> Open.
    let empty_seed = subset.slice_rows(0, 0, SliceMode::ReadOnly).unwrap();
    fb_single.follow(None, None, Some(&empty_seed), &mut budget).unwrap();
    check_sum(&budget, &fb_single, &fb_batch, &fb_into);
    fb_single.follow(None, None, None, &mut budget).unwrap();
    check_sum(&budget, &fb_single, &fb_batch, &fb_into);
    let one = ohlcv_bars(&[600 * MIN]);
    fb_single.follow(Some(&one), Some(&one), None, &mut budget).unwrap();
    check_sum(&budget, &fb_single, &fb_batch, &fb_into);

    drop(fb_single);
    drop(fb_batch);
    drop(fb_into);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn cumulator_repeated_frame_and_last_polling_does_not_leak_budget() {
    let mut budget = MemoryBudget::with_cap(Some(256 * 1024));
    let mut cum = Cumulator::new(TimeFrame::Min5, AggSpec::ohlcv());

    for i in 0..100_i64 {
        cum.append(&ohlcv_bars(&[i * 30 * SEC]), &mut budget).unwrap();
        assert_eq!(budget.committed(), cum.retained_bytes());
    }
    let baseline = cum.retained_bytes();

    for _ in 0..1000 {
        let last = cum.last(&mut budget).unwrap().expect("open period");
        assert_eq!(last.height(), 1);
        drop(last);
        assert_eq!(budget.committed(), baseline);

        let frame = cum.frame(&mut budget).unwrap();
        assert!(frame.height() >= 10);
        drop(frame);
        assert_eq!(budget.committed(), baseline);
    }

    let final_frame = cum.into_frame(&mut budget).unwrap();
    assert!(final_frame.height() >= 10);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn cumulator_from_frame_into_parts_rollover_never_undercharges_sibling_object() {
    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    let sibling = FormingBar::from_bars(
        ohlcv_bars(&(0..20).map(|i| i * SEC).collect::<Vec<_>>()),
        TimeFrame::Min5,
        AggSpec::ohlcv(),
        &mut budget,
    )
    .unwrap();
    let sibling_bytes = sibling.retained_bytes();
    assert_eq!(budget.committed(), sibling_bytes);

    let fine = ohlcv_bars(&(0..50).map(|i| i * SEC).collect::<Vec<_>>());
    let cum = Cumulator::from_frame(&fine, TimeFrame::Min5, AggSpec::ohlcv()).unwrap();
    let (_frame, forming) = cum.into_parts(&mut budget).unwrap();
    let mut forming = forming.expect("open forming bar");
    assert_eq!(
        budget.committed(),
        sibling_bytes + forming.retained_bytes(),
        "into_parts must reserve the handed-off FormingBar on budget"
    );

    // Rolling over shrinks `forming` dramatically; sibling's reservation must stay intact.
    forming
        .fold_bar(&ohlcv_bars(&[10 * MIN]), 0, &mut budget)
        .unwrap();
    assert_eq!(
        budget.committed(),
        sibling_bytes + forming.retained_bytes(),
        "rollover must never under-charge sibling objects"
    );

    drop(forming);
    assert_eq!(budget.committed(), sibling_bytes);
    drop(sibling);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn budgeted_time_entries_refund_each_holder_on_drop() {
    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    let spec = AggSpec::ohlcv();

    // FormingBar entries: from_bars, fold_bar, rollover, refold, follow,
    // callback publication and projection.
    let mut fb = FormingBar::from_bars(ohlcv_bars(&[0]), TimeFrame::Min5, spec.clone(), &mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    fb.fold_bar(&ohlcv_bars(&[MIN]), 0, &mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let _ = fb.refold(&mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let _ = fb.rollover(&ohlcv_bars(&[5 * MIN]), 0, &mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let _ = capture_batch(&mut fb, &ohlcv_bars(&[6 * MIN, 10 * MIN]), &Tz::Utc, None, &mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let _ = capture_checked(&mut fb, &ohlcv_bars(&[11 * MIN, 15 * MIN]), &Tz::Utc, None, &mut budget, |_, _| Ok(()))
        .unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let mut count = 0usize;
    fb.fold_batch_into(
        &mut count,
        &ohlcv_bars(&[16 * MIN, 20 * MIN]),
        &Tz::Utc,
        None,
        &mut budget,
        |_, _, _| Ok(()),
        |n, rows, _, _| {
            *n += rows.height();
            Ok(())
        },
        |e| e,
    )
    .unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let row = fb.refold(&mut budget).unwrap();
    let cloned = fb.try_clone(&mut budget).unwrap();
    assert_eq!(
        budget.committed(),
        fb.reservation_bytes() + cloned.reservation_bytes()
    );
    drop(cloned);
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let rezoned = fb
        .rezoned(&row, &mut budget, |b, _| b.tz_convert(Tz::Utc))
        .unwrap()
        .expect("on-grid rezone");
    assert_eq!(
        budget.committed(),
        fb.reservation_bytes() + rezoned.reservation_bytes()
    );
    drop(rezoned);
    assert_eq!(budget.committed(), fb.reservation_bytes());

    let proj = fb.projected(&row.select(&["close".into()]).unwrap(), &mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes() + proj.reservation_bytes());
    drop(proj);
    assert_eq!(budget.committed(), fb.reservation_bytes());

    fb.follow(Some(&row), Some(&row), None, &mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes());

    // Cumulator entries: append, last, frame, into_parts, into_frame.
    let mut cum1 = Cumulator::new(TimeFrame::Min5, spec.clone());
    cum1.append(&ohlcv_bars(&[0, MIN, 5 * MIN]), &mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes() + cum1.reservation_bytes());
    let _ = cum1.last(&mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes() + cum1.reservation_bytes());
    let _ = cum1.frame(&mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes() + cum1.reservation_bytes());
    let (_df, handed) = cum1.into_parts(&mut budget).unwrap();
    let handed = handed.unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes() + handed.reservation_bytes());

    let mut cum2 = Cumulator::new(TimeFrame::Min5, spec);
    cum2.append(&ohlcv_bars(&[0, 5 * MIN]), &mut budget).unwrap();
    assert_eq!(
        budget.committed(),
        fb.reservation_bytes() + handed.reservation_bytes() + cum2.reservation_bytes()
    );
    let _ = cum2.into_frame(&mut budget).unwrap();
    assert_eq!(budget.committed(), fb.reservation_bytes() + handed.reservation_bytes());

    drop(handed);
    drop(fb);
    assert_eq!(budget.committed(), 0);
}

#[test]
fn cumulator_frame_snapshot_uses_exact_capacity_and_checks_transient() {
    let spec = AggSpec::ohlcv();
    // 1000 closed 1-minute periods + 1 open period = 1001 snapshot rows.
    let ts: Vec<i64> = (0..1001_i64).map(|i| i * MIN).collect();
    let mut ledger = MemoryBudget::with_cap(Some(1 << 20));
    let cum = Cumulator::from_frame_in_budget(
        &ohlcv_bars(&ts), TimeFrame::Min1, spec.clone(), &mut ledger,
    ).unwrap();

    // Independent exact snapshot size: 1001 rows * (5 f64 cols + 1 i64 index) * 8 bytes.
    let exact_data_bytes: u128 = 1001 * 6 * 8;
    // Tight cap well below 2x (96 KB) and 3x (144 KB) must succeed with exact-capacity concat.
    let mut tight = MemoryBudget::with_cap(Some((exact_data_bytes + 4096) as u64));
    assert!(matches!(cum.frame(&mut tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.committed(), 0);
    let filler_bytes = ledger.remaining() - (exact_data_bytes + 4096);
    let filler = MemoryReservation::try_reserve(&mut ledger, 1, filler_bytes, "test filler").unwrap();
    let before = ledger.committed();
    let snap = cum
        .frame(&mut ledger)
        .expect("exact-capacity snapshot must succeed without 2x/3x peak inflation");
    assert_eq!(snap.height(), 1001);
    assert_eq!(snap.allocated_bytes(), exact_data_bytes);
    assert_eq!(
        snap.allocated_bytes(),
        snap.storage_bytes(),
        "read-only snapshot must allocate exact capacity (no live-append doubling)"
    );
    assert_eq!(ledger.committed(), before, "snapshot must leave the ledger unchanged");
    drop(filler);
    drop(cum);
    assert_eq!(ledger.committed(), 0);

    // (Some(closed), None) branch (empty datetime frame -> EmptySeed, last() == None)
    // must still enforce transient admission on budget.
    let empty = ohlcv_bars(&[]);
    let empty_cum = Cumulator::from_frame(&empty, TimeFrame::Min1, spec).unwrap();
    let mut zero = MemoryBudget::with_cap(Some(0));
    let err = empty_cum
        .frame(&mut zero)
        .expect_err("closed-only snapshot must still check transient budget");
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    assert_eq!(zero.committed(), 0);

    let mut small = MemoryBudget::with_cap(Some(1024));
    let empty_snap = empty_cum.frame(&mut small).unwrap();
    assert_eq!(empty_snap.height(), 0);
    assert_eq!(small.committed(), 0);
}

#[test]
fn time_mutations_use_core_reservations() {
    // Compile-time negative trait bound: if `FormingBar` ever implements `Clone`,
    // this associated item call becomes ambiguous and fails to compile.
    trait AmbiguousIfImpl<A> {
        fn assert_not_clone() {}
    }
    impl<T: ?Sized> AmbiguousIfImpl<()> for T {}
    impl<T: Clone> AmbiguousIfImpl<u8> for T {}
    <FormingBar as AmbiguousIfImpl<_>>::assert_not_clone();

    use prod_source::Token::{Ident, Punct};

    fn function_at<'a>(tokens: &[(usize, prod_source::Token<'a>)], at: usize) -> Option<&'a str> {
        tokens[..at].windows(2).enumerate().rev().find_map(|(start, pair)| {
            let [(_, Ident("fn")), (_, Ident(name))] = pair else { return None; };
            let body = tokens[start + 2..at].iter().position(|(_, token)| *token == Punct(b'{'))?;
            let mut depth = 1;
            tokens[start + body + 3..at].iter().all(|(_, token)| {
                match token {
                    Punct(b'{') => depth += 1,
                    Punct(b'}') => depth -= 1,
                    _ => {}
                }
                depth > 0
            }).then_some(*name)
        })
    }

    fn bypasses_reservation(path: &str, tokens: &[(usize, prod_source::Token<'_>)]) -> bool {
        let mut types = std::collections::BTreeSet::from(["MemoryReservation"]);
        for window in tokens.windows(4) {
            match window {
                [(_, Ident("MemoryReservation")), (_, Ident("as")), (_, Ident(alias)), ..]
                | [(_, Ident("type")), (_, Ident(alias)), (_, Punct(b'=')), (_, Ident("MemoryReservation"))] => {
                    types.insert(alias);
                }
                _ => {}
            }
        }
        for (at, window) in tokens.windows(8).enumerate() {
            if matches!(window, [
                (_, Punct(b'<')), (_, Ident(ty)), (_, Ident("as")), (_, Ident("Default")),
                (_, Punct(b'>')), (_, Punct(b':')), (_, Punct(b':')), (_, Ident("default")),
            ] if types.contains(ty))
                && !matches!((path, function_at(tokens, at)), ("cumulate.rs", Some("new")))
            {
                return true;
            }
        }
        for (at, window) in tokens.windows(4).enumerate() {
            let [(_, Ident(ty)), (_, Punct(b':')), (_, Punct(b':')), (_, Ident(method))] = window
            else { continue; };
            let explicitly_typed_default = *ty == "Default" && *method == "default"
                && tokens[..at].iter().rev().take_while(|(_, token)| {
                    !matches!(token, Punct(b';' | b'{' | b'}'))
                }).any(|(_, token)| matches!(token, Ident(name) if types.contains(name)));
            let reservation_constructor =
                types.contains(ty) && matches!(*method, "untracked" | "default");
            if (reservation_constructor || explicitly_typed_default)
                && !matches!((path, function_at(tokens, at)),
                    ("forming_bar/derive.rs", Some("stage_shared_state" | "from_admitted" | "from_restored"))
                    | ("cumulate.rs", Some("new")))
            {
                return true;
            }
        }
        false
    }

    fn bypasses_row_landing(path: &str, tokens: &[(usize, prod_source::Token<'_>)]) -> bool {
        tokens.iter().enumerate().any(|(at, (_, token))| {
            *token == Ident("prepare_row_append")
                && (path != "fold_input.rs" || function_at(tokens, at) != Some("prepare"))
        })
    }

    for (file, owner) in [
        ("forming_bar/derive.rs", "from_admitted"),
        ("forming_bar/derive.rs", "stage_shared_state"),
        ("forming_bar/derive.rs", "from_restored"),
        ("cumulate.rs", "new"),
    ] {
        let code = format!("fn {owner}() {{ MemoryReservation :: untracked (); }}");
        let tokens = prod_source::tokenize_rust(&code);
        assert!(!bypasses_reservation(file, &tokens), "{file}::{owner}");
        assert!(bypasses_reservation("other.rs", &tokens), "{owner}");
    }
    for fixture in [
        "fn live_append() { MemoryReservation :: untracked (); }",
        "fn live_append() { MemoryReservation :: default (); }",
        "fn live_append() { let open = MemoryReservation::untracked; open(); }",
        "fn live_append() { let renamed: MemoryReservation = Default::default(); }",
        "fn live_append() { let renamed = <MemoryReservation as Default>::default; renamed(); }",
        "use library::MemoryReservation as Credit; fn live_append() { let open = Credit::untracked; open(); }",
        "type Credit = MemoryReservation; fn live_append() { Credit::default(); }",
        "fn from_admitted() {} const R: MemoryReservation = MemoryReservation::untracked();",
    ] {
        assert!(bypasses_reservation("forming_bar/derive.rs", &prod_source::tokenize_rust(fixture)), "{fixture}");
    }
    assert!(!bypasses_reservation("other.rs", &prod_source::tokenize_rust(
        "fn live_append() { MemoryReservation :: try_reserve (); }"
    )));
    let tokens = prod_source::tokenize_rust("fn prepare() { frame.prepare_row_append(); }");
    assert!(!bypasses_row_landing("fold_input.rs", &tokens));
    assert!(bypasses_row_landing("forming_bar/follow.rs", &tokens));
    assert!(bypasses_row_landing("fold_input.rs", &prod_source::tokenize_rust(
        "fn rollover() { let stage = DataFrame::prepare_row_append; stage(); }"
    )));

    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    prod_source::collect_rs_files(&src_dir, &mut files);
    let mut violations = Vec::new();
    for path in files {
        if prod_source::is_test_file(&path) {
            continue;
        }
        let rel = path
            .strip_prefix(&src_dir)
            .unwrap_or(&path)
            .display()
            .to_string();
        if rel == "cumulate_fold_invariants.rs" {
            continue;
        }
        let content = fs::read_to_string(&path).expect("read volas-time source");
        let prod = prod_source::prod_source(&content);
        let tokens = prod_source::tokenize_rust(&prod);
        if bypasses_reservation(&rel, &tokens) {
            violations.push(format!("{rel}: live path creates untracked credit"));
        }
        if bypasses_row_landing(&rel, &tokens) {
            violations.push(format!("{rel}: row preparation bypasses the shared landing"));
        }
        for (at, window) in tokens.windows(4).enumerate() {
            if let [(line, Ident("FoldLayout")), (_, Punct(b':')), (_, Punct(b':')),
                (_, Ident("admit_cached"))] = window
            {
                let owner = function_at(&tokens, at);
                if !matches!((rel.as_str(), owner),
                    ("forming_bar/aggregate.rs", Some("fold_one"))
                    | ("forming_bar/follow.rs", Some("stage_first_bar_inner")))
                {
                    violations.push(format!("{rel}:{line}: fold admission in {owner:?}"));
                }
            }
        }
        for (offset, _) in prod.match_indices("VolasError::Memory(") {
            let argument = prod[offset + "VolasError::Memory(".len()..].trim_start();
            let message = argument.strip_prefix('"').and_then(|literal| literal.split('"').next());
            if message.is_some_and(|literal| literal.to_ascii_lowercase().contains("overflow")) {
                let line = prod[..offset].lines().count();
                violations.push(format!("{rel}:{line}: capacity overflow uses Memory"));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "volas-time reservation owner gate violations:\n{}",
        violations.join("\n")
    );
}

fn restore_raw_period(
    timeframe: TimeFrame,
    spec: AggSpec,
    data: &DataFrame,
    budget: &mut MemoryBudget,
) -> volas_core::Result<FormingBar> {
    let key = match data.index().kind() {
        IndexKind::Datetime(labels, tz) if !labels.is_empty() => timeframe.period_start(labels[0], tz)?,
        _ => 0,
    };
    FormingBar::from_restored(timeframe, spec, data.try_clone()?, key, None, budget)
}

fn capture_checked(
    bar: &mut FormingBar,
    fine: &DataFrame,
    tz: &Tz,
    index_name: Option<&str>,
    budget: &mut MemoryBudget,
    mut check: impl FnMut(&str, i64) -> volas_core::Result<()>,
) -> volas_core::Result<(DataFrame, bool)> {
    let mut result = None;
    bar.fold_batch_into(
        &mut result, fine, tz, index_name, budget,
        |_, name, value| check(name, value),
        |result, rows, replaces, _| {
            *result = Some((rows.try_clone()?, replaces));
            Ok(())
        },
        |error| error,
    )?;
    Ok(result.expect("a nonempty fine batch publishes rows"))
}

fn capture_batch(
    bar: &mut FormingBar,
    fine: &DataFrame,
    tz: &Tz,
    index_name: Option<&str>,
    budget: &mut MemoryBudget,
) -> volas_core::Result<(DataFrame, bool)> {
    capture_checked(bar, fine, tz, index_name, budget, |_, _| Ok(()))
}

#[test]
fn same_ledger_text_snapshots_admit_only_the_additional_capacity() {
    const MIB: usize = 1 << 20;
    let fine = str_bars(&[0], vec!["s".repeat(MIB)]);
    let mut ledger = MemoryBudget::with_cap(Some((8 * MIB) as u64));
    let cum = Cumulator::from_frame_in_budget(
        &fine, TimeFrame::Sec1, AggSpec::new(Agg::Last, []), &mut ledger,
    ).unwrap();
    let filler_bytes = ledger.remaining() - 4096;
    let filler = MemoryReservation::try_reserve(&mut ledger, 1, filler_bytes, "test filler").unwrap();
    let before = ledger.committed();
    let row = cum.last(&mut ledger).unwrap().unwrap();
    let frame = cum.frame(&mut ledger).unwrap();
    let text = frame.columns()[0].str_at(0).unwrap();
    assert_eq!(text.len(), MIB);
    assert!(text.as_bytes().iter().all(|&byte| byte == b's'));
    assert_eq!(text.as_ptr(), row.columns()[0].str_at(0).unwrap().as_ptr());
    assert_eq!(ledger.committed(), before);

    let mut foreign = MemoryBudget::with_cap(Some(4096));
    assert!(matches!(cum.last(&mut foreign), Err(VolasError::Memory(_))));
    assert!(matches!(cum.frame(&mut foreign), Err(VolasError::Memory(_))));
    assert_eq!(foreign.committed(), 0);
    let mut foreign = MemoryBudget::with_cap(Some((MIB + 4096) as u64));
    assert_eq!(cum.last(&mut foreign).unwrap().unwrap().columns()[0].str_at(0).unwrap(), text);
    assert_eq!(foreign.committed(), 0);
    drop(cum);
    assert_eq!(ledger.committed(), filler_bytes);
    drop(filler);
    assert_eq!(ledger.committed(), 0);
}

#[test]
fn consuming_count_only_imports_raw_text_when_returning_the_forming_bar() {
    const MIB: usize = 1 << 20;
    let fine = str_bars(&[0], vec!["s".repeat(MIB)]);
    let make = |budget: &mut MemoryBudget| {
        Cumulator::from_frame_in_budget(
            &fine, TimeFrame::Sec1, AggSpec::new(Agg::Count, []), budget,
        ).unwrap()
    };
    let mut source = MemoryBudget::with_cap(Some((8 * MIB) as u64));
    let mut small = MemoryBudget::with_cap(Some(4096));
    let cum = make(&mut source);
    assert_eq!(cum.last(&mut small).unwrap().unwrap().columns()[0].as_i64().unwrap(), [1]);
    assert_eq!(cum.into_frame(&mut small).unwrap().columns()[0].as_i64().unwrap(), [1]);
    assert_eq!((small.committed(), source.committed()), (0, 0));

    assert!(matches!(make(&mut source).into_parts(&mut small), Err(VolasError::Memory(_))));
    assert_eq!((small.committed(), source.committed()), (0, 0));
    let mut foreign = MemoryBudget::with_cap(Some((MIB + 4096) as u64));
    let (out, forming) = make(&mut source).into_parts(&mut foreign).unwrap();
    let forming = forming.unwrap();
    assert_eq!(out.columns()[0].as_i64().unwrap(), [1]);
    assert_eq!(forming.bars().unwrap().columns()[0].str_at(0).unwrap().len(), MIB);
    assert_eq!(source.committed(), 0);
    assert_eq!(foreign.committed(), forming.reservation_bytes());
    assert!((MIB as u128..MIB as u128 + 4096).contains(&foreign.committed()));
    drop(forming);
    assert_eq!(foreign.committed(), 0);
}
