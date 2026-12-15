//! Lifecycle tests for `FormingBar` and `Cumulator`: folding, resending,
//! rollover, refold, column projection, two-phase restore admission, and handoff.

use volas_core::{
    datetime, Column, DType, DataFrame, Index, IndexKind, MemoryBudget, Tz, ValueConflict,
    VolasError,
};
use volas_time::{Agg, AggSpec, Cumulator, FoldOutcome, FormingBar, RestoredOpenMeta, TimeFrame};

fn bar_frame(stamps: &[&str], open: &[f64], high: &[f64], low: &[f64], close: &[f64], vol: &[f64]) -> DataFrame {
    let idx: Vec<i64> = stamps.iter().map(|s| datetime::parse_ns(s).unwrap()).collect();
    DataFrame::new(
        vec!["open".into(), "high".into(), "low".into(), "close".into(), "volume".into()],
        vec![
            Column::f64(open.to_vec()),
            Column::f64(high.to_vec()),
            Column::f64(low.to_vec()),
            Column::f64(close.to_vec()),
            Column::f64(vol.to_vec()),
        ],
        Some(Index::new(None, IndexKind::Datetime(idx.into(), Tz::Utc)).unwrap()),
    )
    .unwrap()
}

#[test]
fn forming_bar_fold_bar_updates_revises_and_rolls_over() {
    let mut budget = MemoryBudget::host_default();
    let seed = bar_frame(&["2024-01-01 00:00:00"], &[10.0], &[15.0], &[9.0], &[12.0], &[100.0]);
    let mut fb = FormingBar::from_bars(seed, TimeFrame::Min5, AggSpec::ohlcv(), &mut budget).unwrap();

    assert_eq!(fb.time_frame(), TimeFrame::Min5);
    assert_eq!(fb.open_key(), Some(datetime::parse_ns("2024-01-01 00:00:00").unwrap()));
    assert_eq!(fb.last_ts(), Some(datetime::parse_ns("2024-01-01 00:00:00").unwrap()));

    // Same-period append.
    let bar2 = bar_frame(&["2024-01-01 00:01:00"], &[12.0], &[20.0], &[8.0], &[18.0], &[50.0]);
    match fb.fold_bar(&bar2, 0, &mut budget).unwrap() {
        FoldOutcome::Updated { row, replaced_last_fine } => {
            assert!(!replaced_last_fine);
            assert_eq!(row.column("open").unwrap().as_f64().unwrap()[0], 10.0);
            assert_eq!(row.column("high").unwrap().as_f64().unwrap()[0], 20.0);
            assert_eq!(row.column("low").unwrap().as_f64().unwrap()[0], 8.0);
            assert_eq!(row.column("close").unwrap().as_f64().unwrap()[0], 18.0);
            assert_eq!(row.column("volume").unwrap().as_f64().unwrap()[0], 150.0);
        }
        FoldOutcome::RolledOver { .. } => panic!("expected same-period update"),
    }

    // Same-timestamp re-send revises the last fine bar without double-counting.
    let bar2_rev = bar_frame(&["2024-01-01 00:01:00"], &[12.0], &[16.0], &[9.5], &[14.0], &[75.0]);
    match fb.fold_bar(&bar2_rev, 0, &mut budget).unwrap() {
        FoldOutcome::Updated { row, replaced_last_fine } => {
            assert!(replaced_last_fine);
            assert_eq!(row.column("high").unwrap().as_f64().unwrap()[0], 16.0);
            assert_eq!(row.column("low").unwrap().as_f64().unwrap()[0], 9.0);
            assert_eq!(row.column("close").unwrap().as_f64().unwrap()[0], 14.0);
            assert_eq!(row.column("volume").unwrap().as_f64().unwrap()[0], 175.0);
        }
        FoldOutcome::RolledOver { .. } => panic!("expected re-send update"),
    }

    // Cross-period rollover closes previous period and emits new period row.
    let bar3 = bar_frame(&["2024-01-01 00:05:00"], &[30.0], &[35.0], &[29.0], &[33.0], &[10.0]);
    match fb.fold_bar(&bar3, 0, &mut budget).unwrap() {
        FoldOutcome::RolledOver { closed_key, new_row } => {
            assert_eq!(closed_key, datetime::parse_ns("2024-01-01 00:00:00").unwrap());
            assert_eq!(new_row.column("open").unwrap().as_f64().unwrap()[0], 30.0);
            assert_eq!(new_row.column("volume").unwrap().as_f64().unwrap()[0], 10.0);
        }
        FoldOutcome::Updated { .. } => panic!("expected rollover"),
    }
    assert_eq!(fb.open_key(), Some(datetime::parse_ns("2024-01-01 00:05:00").unwrap()));
}

#[test]
fn forming_bar_rollover_refold_and_select_columns() {
    let mut budget = MemoryBudget::host_default();
    let bars = bar_frame(
        &["2024-01-01 00:00:00", "2024-01-01 00:02:00"],
        &[10.0, 11.0],
        &[15.0, 17.0],
        &[8.0, 9.0],
        &[12.0, 16.0],
        &[40.0, 60.0],
    );
    let mut fb = restore_raw_period(TimeFrame::Min5, AggSpec::ohlcv(), &bars, &mut budget).unwrap();

    // Refold computes the aggregate from the open bars.
    let row = fb.refold(&mut budget).unwrap();
    assert_eq!(row.column("volume").unwrap().as_f64().unwrap()[0], 100.0);

    // Explicit rollover rejects same-period bar and accepts later-period bar.
    let same_period = bar_frame(&["2024-01-01 00:03:00"], &[1.0], &[1.0], &[1.0], &[1.0], &[1.0]);
    assert!(matches!(fb.rollover(&same_period, 0, &mut budget), Err(VolasError::Value(_))));

    let later = bar_frame(&["2024-01-01 00:10:00"], &[20.0], &[22.0], &[19.0], &[21.0], &[5.0]);
    let rolled = fb.rollover(&later, 0, &mut budget).unwrap();
    assert_eq!(rolled.column("open").unwrap().as_f64().unwrap()[0], 20.0);

    // Column projection preserves open bars and filters spec.
    let kept = rolled.select(&["close".into(), "volume".into()]).unwrap();
    let projected = fb.projected(&kept, &mut budget).unwrap();
    assert_eq!(projected.bars().unwrap().names(), &["close", "volume"]);
    let snap = projected.snapshot();
    assert_eq!(snap.time_frame, TimeFrame::Min5);
    assert!(snap.open_bars.is_some());
    assert!(snap.empty_raw_seed.is_none());
}

#[test]
fn restored_period_rejects_off_grid_display_and_mismatched_open_bars() {
    let t0 = datetime::parse_ns("2024-01-01 00:00:00").unwrap();
    let t5 = datetime::parse_ns("2024-01-01 00:05:00").unwrap();
    let t_bad = datetime::parse_ns("2024-01-01 00:03:00").unwrap();

    assert_eq!(FormingBar::admit_labels(TimeFrame::Min5, &Tz::Utc, [t0, t5].into_iter()).unwrap(), Some(t5));
    let err = FormingBar::admit_labels(TimeFrame::Min5, &Tz::Utc, [t0, t_bad].into_iter()).unwrap_err();
    assert_eq!(
        err,
        VolasError::value_conflict(ValueConflict::LabelOffTimeFrameGrid {
            interval: "5m".into(),
            label: "2024-01-01 00:03:00+00:00".into(),
        })
    );
    assert_eq!(err.detail().as_ref(), "time_frame 5m: label 2024-01-01 00:03:00+00:00 is not a period start");

    let spec = AggSpec::new(Agg::Last, [("volume".into(), Agg::Sum)]);
    let main = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64(vec![10.0, 20.0]), Column::f64(vec![100.0, 50.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![t0, t5].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();
    let open = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![Column::f64(vec![20.0]), Column::f64(vec![50.0])],
        Some(Index::new(None, IndexKind::Datetime(vec![t5 + 60_000_000_000].into(), Tz::Utc)).unwrap()),
    )
    .unwrap();

    let forming = FormingBar::admit_restored_header(
        true,
        Some(&Tz::Utc),
        Some(t5),
        &main,
        TimeFrame::Min5,
        &spec,
        true,
    )
    .unwrap();
    assert_eq!(forming, Some(t5));

    assert!(matches!(
        FormingBar::admit_restored_header(true, Some(&Tz::Utc), Some(t5), &main, TimeFrame::Min5, &spec, false),
        Err(VolasError::Value(_))
    ));

    let meta = RestoredOpenMeta {
        spec: &spec,
        data_names: main.names(),
        data_dtypes: &[DType::F64, DType::F64],
        main_tz: &Tz::Utc,
        time_frame: TimeFrame::Min5,
        forming_key: forming,
        open_names: open.names(),
        open_dtypes: &[DType::F64, DType::F64],
        open_tz: Some(&Tz::Utc),
    };
    FormingBar::admit_restored_open_meta(&meta, [t5 + 60_000_000_000].into_iter()).unwrap();

    assert!(matches!(
        FormingBar::admit_restored_open_meta(&meta, [t0].into_iter()),
        Err(VolasError::Value(_))
    ));

    let mut budget = MemoryBudget::host_default();
    let restored = FormingBar::from_restored(TimeFrame::Min5, spec, open, t5, None, &mut budget).unwrap();
    assert_eq!(restored.open_key(), Some(t5));
    assert_eq!(restored.raw_bars_or_seed().map(DataFrame::height), Some(1));
}

#[test]
fn cumulator_into_parts_hands_off_forming_bar() {
    let fine = bar_frame(
        &["2024-01-01 00:00:00", "2024-01-01 00:01:00", "2024-01-01 00:05:00"],
        &[10.0, 11.0, 20.0],
        &[15.0, 16.0, 25.0],
        &[5.0, 6.0, 15.0],
        &[11.0, 12.0, 21.0],
        &[100.0, 50.0, 10.0],
    );
    let mut budget = MemoryBudget::host_default();
    let cum = Cumulator::from_frame(&fine, TimeFrame::Min5, AggSpec::ohlcv()).unwrap();
    let (frame, forming) = cum.into_parts(&mut budget).unwrap();
    assert_eq!(frame.height(), 2);
    let forming = forming.unwrap();
    assert_eq!(forming.open_key(), Some(datetime::parse_ns("2024-01-01 00:05:00").unwrap()));
    assert_eq!(forming.bars().unwrap().height(), 1);
}

#[test]
fn forming_bar_seeded_rename_rezone_follow_and_fold_batch() {
    use std::collections::HashMap;

    let bars = bar_frame(
        &["2024-01-01 00:00:00", "2024-01-01 00:05:00"],
        &[10.0, 20.0],
        &[15.0, 25.0],
        &[5.0, 15.0],
        &[11.0, 21.0],
        &[100.0, 50.0],
    );
    let mut budget = MemoryBudget::host_default();
    let mut forming = FormingBar::seeded(TimeFrame::Min5, AggSpec::ohlcv(), &bars, &mut budget).unwrap();
    assert_eq!(forming.last_ts(), Some(datetime::parse_ns("2024-01-01 00:05:00").unwrap()));

    let mut mapping = HashMap::new();
    mapping.insert("volume".to_string(), "vol".to_string());
    let renamed = forming.renamed(&mapping, &mut budget).unwrap();
    assert!(renamed.bars().unwrap().has_column("vol"));

    let mut rezone_budget = MemoryBudget::host_default();
    let rezoned = forming
        .rezoned(&bars, &mut rezone_budget, |b, _| b.tz_convert(Tz::Utc))
        .unwrap()
        .expect("still on grid");
    assert_eq!(rezoned.bars().unwrap().height(), 1);
    assert_eq!(rezone_budget.committed(), rezoned.retained_bytes());
    drop(rezoned);
    assert_eq!(rezone_budget.committed(), 0);

    let fine = bar_frame(
        &["2024-01-01 00:06:00", "2024-01-01 00:10:00"],
        &[21.0, 30.0],
        &[26.0, 35.0],
        &[16.0, 25.0],
        &[22.0, 31.0],
        &[25.0, 40.0],
    );
    let mut budget = MemoryBudget::host_default();
    let (rows, replaces_forming) = capture_batch(&mut forming, &fine, &Tz::Utc, None, &mut budget)
        .unwrap();
    assert!(replaces_forming);
    assert_eq!(rows.height(), 2);
    assert_eq!(rows.column("volume").unwrap().get_f64(0), 75.0);
    assert_eq!(rows.column("volume").unwrap().get_f64(1), 40.0);

    let stale = bar_frame(
        &["2024-01-01 00:01:00"],
        &[1.0],
        &[2.0],
        &[0.5],
        &[1.5],
        &[1.0],
    );
    assert!(capture_batch(&mut forming, &stale, &Tz::Utc, None, &mut budget).is_err());
    assert_eq!(forming.last_ts(), Some(datetime::parse_ns("2024-01-01 00:10:00").unwrap()));
}

#[test]
fn derived_periods_attach_to_the_destination_budget_and_refund_on_drop() {
    use std::collections::HashMap;

    let grid = TimeFrame::Min5;
    let spec = AggSpec::new(Agg::Last, []);
    let index = Index::new(None, IndexKind::Datetime(vec![0, 300_000_000_000].into(), Tz::Utc)).unwrap();
    let display = DataFrame::new(
        vec!["label".into()],
        vec![Column::str(vec!["a".repeat(4_096), "b".repeat(4_096)])],
        Some(index),
    ).unwrap();
    let mut source_budget = MemoryBudget::host_default();
    let source = FormingBar::seeded(grid, spec.clone(), &display, &mut source_budget).unwrap();
    let open = source.bars().unwrap();
    let last_ts = 300_000_000_000;
    let mapping = HashMap::from([("label".to_owned(), "name".to_owned())]);
    let source_bytes = source_budget.committed();

    let create = |entry, budget: &mut MemoryBudget| match entry {
        "renamed" => source.renamed(&mapping, budget),
        "relabelled" => source.relabelled(&display, budget).map(Option::unwrap),
        "reseeded" => source.reseeded(&display, budget),
        "seeded" => FormingBar::seeded(grid, spec.clone(), &display, budget),
        "restored" => FormingBar::from_restored(grid, spec.clone(), open.try_clone()?, last_ts, None, budget),
        "cumulated" => restore_raw_period(grid, spec.clone(), open, budget),
        _ => unreachable!(),
    };

    for entry in ["renamed", "relabelled", "reseeded", "seeded", "restored", "cumulated"] {
        let mut budget = MemoryBudget::with_cap(Some(4_095));
        assert!(matches!(create(entry, &mut budget), Err(VolasError::Memory(_))), "{entry}");
        assert_eq!(budget.committed(), 0, "{entry}");
        let mut budget = MemoryBudget::with_cap(Some(32_768));
        let derived = create(entry, &mut budget).unwrap();
        assert_eq!(derived.last_ts(), Some(last_ts), "{entry}");
        assert_eq!(derived.bars().unwrap().height(), 1, "{entry}");
        assert!(budget.committed() >= 4_096 + 2 * 4 + 8, "{entry}");
        assert_eq!(budget.committed(), derived.reservation_bytes(), "{entry}");
        assert_eq!(budget.committed(), derived.retained_bytes(), "{entry}");
        drop(derived);
        assert_eq!(budget.committed(), 0, "{entry}");
        assert_eq!(source_budget.committed(), source_bytes, "{entry}");
    }
}

#[test]
fn readonly_numeric_slab_is_admitted_once_by_forming_bar() {
    let rows = 500;
    let width = 20;
    let frame = DataFrame::new(
        (0..width).map(|col| format!("x{col}")).collect(),
        (0..width).map(|col| Column::f64(vec![col as f64 + 1.0; rows])).collect(),
        Some(Index::new(None, IndexKind::Datetime(
            (0..rows as i64).map(|row| row * 1_000_000_000).collect::<Vec<_>>().into(),
            Tz::Utc,
        )).unwrap()),
    ).unwrap();
    let slab = frame.slice_rows(0, rows, volas_core::SliceMode::ReadOnly).unwrap();
    let mut budget = MemoryBudget::with_cap(Some(500_000));
    let mut forming = FormingBar::from_bars(
        slab, TimeFrame::Day1, AggSpec::new(Agg::Sum, []), &mut budget,
    ).unwrap();
    // Each input value and label is an f64/i64 word. The packed values
    // occupy one allocation regardless of the number of column views.
    assert!(budget.committed() >= ((1 + width) * rows * 8) as u128);
    let row = forming.refold(&mut budget).unwrap();
    for col in 0..width {
        assert_eq!(row.columns()[col].get_f64(0), rows as f64 * (col as f64 + 1.0));
    }
    drop(forming);
    assert_eq!(budget.committed(), 0);
}

// A signed net count detects freed live storage as well as leaked allocations.
mod heap {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        static LIVE: Cell<Option<i128>> = const { Cell::new(None) };
        static PEAK: Cell<i128> = const { Cell::new(0) };
    }

    struct Counting;

    fn record(bytes: i128) {
        let _ = LIVE.try_with(|live| {
            if let Some(count) = live.get() {
                let next = count + bytes;
                live.set(Some(next));
                PEAK.set(PEAK.get().max(next));
            }
        });
    }

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc(layout) };
            if !ptr.is_null() {
                record(layout.size() as i128);
            }
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            record(-(layout.size() as i128));
            unsafe { System.dealloc(ptr, layout) };
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            let ptr = unsafe { System.realloc(ptr, layout, size) };
            if !ptr.is_null() {
                record(size as i128 - layout.size() as i128);
            }
            ptr
        }
    }

    #[global_allocator]
    static ALLOCATOR: Counting = Counting;

    pub(super) fn measure_peak<T>(op: impl FnOnce() -> T) -> (T, i128) {
        PEAK.set(0);
        let (out, _) = measure(op);
        (out, PEAK.get())
    }

    pub(super) fn measure<T>(op: impl FnOnce() -> T) -> (T, i128) {
        LIVE.set(Some(0));
        let out = op();
        let bytes = LIVE.replace(None).expect("active heap measurement");
        (out, bytes)
    }
}

fn text_period_bars(ts: i64, bytes: usize) -> DataFrame {
    DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::str(vec!["a".repeat(bytes)]), Column::str(vec!["b".repeat(bytes)])],
        Some(Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap()),
    ).unwrap()
}

#[test]
fn rejected_text_ticks_preserve_resident_heap_and_ledger() {
    let spec = AggSpec::new(Agg::Last, []);
    let input = text_period_bars(1_000_000_000, 50_400);

    for forming_bar in [true, false] {
        let (mut rejected, mut accepted) = (0, 0);
        for cap in (16_000..=720_000).step_by(4_000).chain([605_560, 620_000]) {
            let seed = text_period_bars(0, 8);
            let mut budget = MemoryBudget::with_cap(Some(cap));
            let mut forming = None;
            let mut cumulator = Cumulator::new(TimeFrame::Min1, spec.clone());
            if forming_bar {
                forming = Some(FormingBar::from_bars(seed, TimeFrame::Min1, spec.clone(), &mut budget).unwrap());
            } else {
                cumulator.append(&seed, &mut budget).unwrap();
            }
            let retained = forming.as_ref().map_or_else(|| cumulator.retained_bytes(), FormingBar::retained_bytes);
            let committed = budget.committed();
            let (refused, leaked) = heap::measure(|| {
                let attempt = if let Some(forming) = &mut forming {
                    forming.fold_bar(&input, 0, &mut budget).map(drop)
                } else {
                    cumulator.append(&input, &mut budget)
                };
                match attempt {
                    Ok(()) => false,
                    Err(VolasError::Memory(_)) => true,
                    Err(other) => panic!("cap {cap}: {other}"),
                }
            });
            let after = forming.as_ref().map_or_else(|| cumulator.retained_bytes(), FormingBar::retained_bytes);
            let open = forming.as_ref().or_else(|| cumulator.forming_bar()).unwrap();
            if refused {
                rejected += 1;
                assert_eq!(after, retained, "cap {cap}");
                assert_eq!(budget.committed(), committed, "cap {cap}");
                assert_eq!(leaked, 0, "cap {cap}");
                assert!(open.bars().unwrap().equals(&text_period_bars(0, 8)));
            } else {
                accepted += 1;
                assert_eq!(budget.committed(), after);
                assert_eq!(open.bars().unwrap().height(), 2);
            }
        }
        assert!(rejected > 0 && accepted > 0);
    }
}

#[test]
fn sixteen_text_periods_share_the_heap_cap() {
    const CAP: u64 = 620_000;
    let input = text_period_bars(1_000_000_000, 50_400);
    let spec = AggSpec::new(Agg::Last, []);
    let mut bars = Vec::with_capacity(16);
    let mut budget = MemoryBudget::with_cap(Some(CAP));
    let (accepted, live) = heap::measure(|| {
        let mut accepted = [false; 16];
        for folded in &mut accepted {
            let mut bar = FormingBar::from_bars(
                text_period_bars(0, 8), TimeFrame::Min1, spec.clone(), &mut budget,
            ).unwrap();
            let bytes = bar.retained_bytes();
            let committed = budget.committed();
            match bar.fold_bar(&input, 0, &mut budget) {
                Ok(_) => {
                    *folded = true;
                    assert_eq!(bar.bars().unwrap().height(), 2);
                }
                Err(VolasError::Memory(_)) => {
                    assert_eq!(bar.retained_bytes(), bytes);
                    assert_eq!(budget.committed(), committed);
                    assert_eq!(bar.bars().unwrap().height(), 1);
                }
                Err(other) => panic!("{other}"),
            }
            bars.push(bar);
        }
        accepted
    });
    assert!(accepted.contains(&false));
    assert!(accepted.contains(&true));
    assert_eq!(bars.len(), 16);
    // Count only fixed metadata. Empty positional frames with existing
    // column owners measure the schema, column directory, and index wrapper
    // without allocating data. The raw and aggregate frames each own two
    // UTF-8 columns (offsets and bytes) and one datetime label buffer.
    let empty = Column::str(Vec::new());
    let (_schema, frame_metadata) = heap::measure(|| {
        DataFrame::new(
            vec!["a".into(), "b".into()],
            vec![empty.clone(), empty.clone()],
            None,
        ).unwrap()
    });
    let buffer_owners = 5 * volas_core::BUFFER_OWNER_BYTES as i128;
    // Each checkpoint owns a source field table. Successful folds also
    // cache a separate table for admitting subsequent inputs. Each table
    // has two String, DType, CombineOp records and a shared Vec owner.
    let (_layout, layout_metadata) = heap::measure(|| {
        std::sync::Arc::new(vec![
            ("a".to_owned(), DType::Utf8, volas_core::CombineOp::Replace),
            ("b".to_owned(), DType::Utf8, volas_core::CombineOp::Replace),
        ])
    });
    let layout_count = bars.len() + accepted.into_iter().filter(|folded| *folded).count();
    let fixed_metadata = (frame_metadata + buffer_owners) * 2 * bars.len() as i128
        + layout_metadata * layout_count as i128;
    let metered_heap = live - fixed_metadata;
    assert!(metered_heap > 0 && metered_heap <= i128::from(CAP), "resident data and state heap {metered_heap}, cap {CAP}");
    assert!(budget.committed() <= u128::from(CAP));
    assert_eq!(budget.committed(), bars.iter().map(FormingBar::retained_bytes).sum());
    drop(bars);
    assert_eq!(budget.committed(), 0);
}

fn constant_float_bars(timestamps: Vec<i64>) -> DataFrame {
    let len = timestamps.len();
    DataFrame::new(
        ["open", "high", "low", "close", "volume"].map(str::to_owned).to_vec(),
        (0..5).map(|_| Column::f64(vec![1.0; len])).collect(),
        Some(Index::new(None, IndexKind::Datetime(timestamps.into(), Tz::Utc)).unwrap()),
    ).unwrap()
}

#[test]
fn spare_raw_capacity_accepts_a_tick_with_only_checkpoint_headroom() {
    const SEC: i64 = 1_000_000_000;
    const RAW_BYTES: u128 = 6 * 2048 * 8;
    const HEADROOM: u128 = 8_192;
    let tf = TimeFrame::Day1;
    let spec = AggSpec::ohlcv();
    let mut source = MemoryBudget::host_default();
    let mut fb = FormingBar::from_bars(constant_float_bars(vec![0]), tf, spec.clone(), &mut source).unwrap();
    let mut cum = Cumulator::new(tf, spec);
    cum.append(&constant_float_bars(vec![0]), &mut source).unwrap();
    for t in 1..1500 {
        let tick = constant_float_bars(vec![t * SEC]);
        fb.fold_bar(&tick, 0, &mut source).unwrap();
        cum.append(&tick, &mut source).unwrap();
    }
    assert_eq!(fb.bars().unwrap().allocated_bytes(), RAW_BYTES);
    assert_eq!(cum.forming_bar().unwrap().bars().unwrap().allocated_bytes(), RAW_BYTES);
    let tick = constant_float_bars(vec![1500 * SEC]);
    let mut fb_budget = MemoryBudget::with_cap(Some((fb.retained_bytes() + HEADROOM) as u64));
    let mut cum_budget = MemoryBudget::with_cap(Some((cum.retained_bytes() + HEADROOM) as u64));
    let FoldOutcome::Updated { row, .. } = fb.fold_bar(&tick, 0, &mut fb_budget).unwrap() else {
        panic!("expected same-period fold");
    };
    cum.append(&tick, &mut cum_budget).unwrap();
    assert_eq!(row.column("volume").unwrap().get_f64(0), 1501.0);
    let last = cum.last(&mut MemoryBudget::host_default()).unwrap().unwrap();
    assert_eq!(last.column("volume").unwrap().get_f64(0), 1501.0);
    assert_eq!(fb.bars().unwrap().allocated_bytes(), RAW_BYTES);
    assert_eq!(cum.forming_bar().unwrap().bars().unwrap().allocated_bytes(), RAW_BYTES);
    assert_eq!(source.committed(), 0);
    assert_eq!(fb_budget.committed(), fb.retained_bytes());
    assert_eq!(cum_budget.committed(), cum.retained_bytes());
}

#[test]
fn single_tick_budget_threshold_is_at_most_three_tick_batch_threshold() {
    fn first_passing_cap(batch: bool) -> u64 {
        let seed = constant_float_bars((0..1500).map(|t| t * 1_000_000_000).collect());
        let spec = AggSpec::ohlcv();
        let ticks = constant_float_bars((1500..1503).map(|t| t * 1_000_000_000).collect());
        let can_fold = |cap| {
            let mut source = MemoryBudget::host_default();
            let roomy_seed = seed.slice_rows(0, seed.height(), volas_core::SliceMode::LiveAppend).unwrap();
            let mut bar = FormingBar::from_bars(roomy_seed, TimeFrame::Day1, spec.clone(), &mut source).unwrap();
            let mut budget = MemoryBudget::with_cap(Some(cap));
            let result = if batch {
                capture_batch(&mut bar, &ticks, &Tz::Utc, None, &mut budget).map(|(row, _)| row)
            } else {
                bar.fold_bar(&ticks, 0, &mut budget).map(|out| match out {
                    FoldOutcome::Updated { row, .. } => row,
                    FoldOutcome::RolledOver { .. } => panic!("expected same-period fold"),
                })
            };
            match result {
                Ok(row) => {
                    assert_eq!(row.column("volume").unwrap().get_f64(0), if batch { 1503.0 } else { 1501.0 });
                    true
                }
                Err(VolasError::Memory(_)) => false,
                Err(error) => panic!("{error}"),
            }
        };
        let (mut lower, mut upper) = (0, 1 << 20);
        assert!(can_fold(upper));
        while upper - lower > 1 {
            let cap = lower + (upper - lower) / 2;
            if can_fold(cap) {
                upper = cap;
            } else {
                lower = cap;
            }
        }
        assert!(!can_fold(lower));
        assert!(can_fold(upper));
        upper
    }
    assert!(first_passing_cap(false) <= first_passing_cap(true));
}

#[test]
fn batch_callback_reuses_shared_tails_and_admits_publication_at_the_exact_peak() {
    const SPARE: usize = 8192;
    const RAW_BYTES: u128 = 6 * SPARE as u128 * 8;
    // Two five-column checkpoint branches, their exact sum workspaces, the
    // operation table, and one row with six 8-byte values.
    const AGGREGATE_BYTES: u128 = 2808;
    const PUBLISH_BYTES: u128 = 16_384;
    const EXACT_CAP: u128 = RAW_BYTES + 2 * AGGREGATE_BYTES + PUBLISH_BYTES;
    fn spare_seed() -> DataFrame {
        let values = || {
            let mut buf = Vec::with_capacity(SPARE);
            buf.extend([1.0; 3]);
            Column::f64(buf)
        };
        let mut labels = Vec::with_capacity(SPARE);
        labels.extend([100, 200, 300]);
        DataFrame::new(
            ["open", "high", "low", "close", "volume"].map(str::to_owned).to_vec(),
            (0..5).map(|_| values()).collect(),
            Some(Index::new(None, IndexKind::Datetime(labels.into(), Tz::Utc)).unwrap()),
        ).unwrap()
    }
    fn pointers(frame: &DataFrame) -> [usize; 6] {
        let IndexKind::Datetime(labels, _) = frame.index().kind() else { unreachable!() };
        std::array::from_fn(|pos| {
            if pos == 5 { labels.as_ptr() as usize }
            else { frame.columns()[pos].as_f64().unwrap().as_ptr() as usize }
        })
    }

    for short in [true, false] {
        let mut budget = MemoryBudget::with_cap(Some((EXACT_CAP - u128::from(short)) as u64));
        let before = spare_seed();
        let mut bar = FormingBar::from_bars(spare_seed(), TimeFrame::Day1, AggSpec::ohlcv(), &mut budget).unwrap();
        let before_ptrs = pointers(bar.bars().unwrap());
        let before_account = budget.committed();
        assert_eq!(before_account, RAW_BYTES + AGGREGATE_BYTES);
        let incoming = constant_float_bars(vec![400, 500]);
        let mut published = None;
        let (result, peak) = heap::measure_peak(|| bar.fold_batch_into(
            &mut published, &incoming, &Tz::Utc, None, &mut budget,
            |_, _, _| Ok(()),
            |target, rows, replaces, budget| {
                assert!(replaces);
                assert_eq!(rows.columns()[4].as_f64().unwrap(), [5.0]);
                budget.check_transient(1, PUBLISH_BYTES, "publication buffer")?;
                *target = Some(rows.height());
                Ok(())
            },
            |error| error,
        ));
        assert_eq!(pointers(bar.bars().unwrap()), before_ptrs);
        assert_eq!(budget.committed(), before_account);
        assert_eq!(bar.reservation_bytes(), before_account);
        if short {
            assert!(matches!(result, Err(VolasError::Memory(_))));
            assert_eq!(published, None);
            assert!(bar.bars().unwrap().equals(&before));
        } else {
            result.unwrap();
            assert_eq!(published, Some(1));
            assert_eq!(bar.bars().unwrap().height(), 5);
            assert_eq!(bar.last_ts(), Some(500));
            assert!(peak > AGGREGATE_BYTES as i128 && peak < PUBLISH_BYTES as i128, "{peak}");
        }
    }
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
fn cross_period_batches_refund_each_released_draft_before_publication() {
    const MINUTE: i64 = 60_000_000_000;
    let fixture = |periods: usize, ticks: usize| {
        let labels = (0..periods).flat_map(|period| {
            (0..ticks).map(move |tick| period as i64 * MINUTE + tick as i64)
        }).collect::<Vec<_>>();
        let values = |offset: f64| {
            (0..labels.len()).map(|row| (row % ticks) as f64 + offset).collect()
        };
        let columns = [
            Column::f64(values(10.0)),
            Column::f64(values(20.0)),
            Column::f64(values(0.0)),
            Column::f64(values(12.0)),
            Column::f64(vec![2.0; labels.len()]),
        ];
        DataFrame::new(
            ["open", "high", "low", "close", "volume"].map(str::to_owned).to_vec(),
            columns.into(),
            Some(Index::new(None, IndexKind::Datetime(labels.into(), Tz::Utc)).unwrap()),
        ).unwrap()
    };
    let empty = constant_float_bars(vec![]);
    for (periods, ticks, cap) in [(8, 4096, 1 << 20), (48, 1, 1 << 16)] {
        let fine = fixture(periods, ticks);
        for limit in [cap, 256] {
            let mut source = MemoryBudget::host_default();
            let mut bar = FormingBar::from_restored(
                TimeFrame::Min1, AggSpec::ohlcv(), empty.try_clone().unwrap(), 0, None, &mut source,
            ).unwrap();
            let prior = source.committed();
            let mut budget = MemoryBudget::with_cap(Some(limit));
            let mut published = 0;
            let (result, peak) = heap::measure_peak(|| bar.fold_batch_into(
                &mut published, &fine, &Tz::Utc, None, &mut budget,
                |_, _, _| Ok(()),
                |calls, output, replaces, budget| {
                    assert_eq!(*calls, 0);
                    *calls += 1;
                    assert!(!replaces);
                    assert_eq!(output.height(), periods);
                    let IndexKind::Datetime(labels, _) = output.index().kind() else { panic!() };
                    for (period, &label) in labels.iter().enumerate() {
                        assert_eq!(label, period as i64 * MINUTE);
                        let expected = [10.0, 19.0 + ticks as f64, 0.0, 11.0 + ticks as f64,
                            2.0 * ticks as f64];
                        for (column, value) in output.columns().iter().zip(expected) {
                            assert_eq!(column.get_f64(period), value);
                        }
                    }
                    budget.check_transient(periods, 4096, "publication buffer")?;
                    Ok(())
                },
                |error| error,
            ));
            if limit == cap {
                result.unwrap();
                assert!(peak > 0 && peak < i128::from(cap), "observed peak {peak}, cap {cap}");
                assert_eq!(published, 1);
                assert_eq!(bar.open_key(), Some((periods - 1) as i64 * MINUTE));
                let raw = bar.bars().unwrap();
                let start = fine.height() - ticks;
                assert!(raw.equals(&fine.slice_rows(start, fine.height(), volas_core::SliceMode::ReadOnly).unwrap()));
                assert_eq!(budget.committed(), bar.retained_bytes());
                assert_eq!(source.committed(), 0);
            } else {
                assert!(matches!(result, Err(VolasError::Memory(_))));
                assert_eq!(published, 0);
                assert!(bar.empty_raw_seed().unwrap().equals(&empty));
                assert_eq!(bar.last_ts(), None);
                assert_eq!(source.committed(), prior);
                assert_eq!(budget.committed(), 0);
            }
            drop(bar);
            assert_eq!((source.committed(), budget.committed()), (0, 0));
        }
    }
}
