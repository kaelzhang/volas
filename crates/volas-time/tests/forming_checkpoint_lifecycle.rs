//! Checkpoint restoration, callback publication and resident heap accounting.

#[path = "support/forming_bar.rs"]
mod forming_bar;

use forming_bar::capture_batch;
use volas_core::{datetime, Column, DType, DataFrame, Index, IndexKind, MemoryBudget, Tz, ValueConflict, VolasError};
use volas_time::{Agg, AggSpec, Cumulator, FoldOutcome, FormingBar, RestoredOpenMeta, TimeFrame};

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
            let retained = match &forming {
                Some(bar) => bar.retained_bytes_in_budget(&mut budget).unwrap(),
                None => cumulator.retained_bytes_in_budget(&mut budget).unwrap(),
            };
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
            let after = match &forming {
                Some(bar) => bar.retained_bytes_in_budget(&mut budget).unwrap(),
                None => cumulator.retained_bytes_in_budget(&mut budget).unwrap(),
            };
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
        for _ in &accepted {
            bars.push(FormingBar::from_bars(
                text_period_bars(0, 8), TimeFrame::Min1, spec.clone(), &mut budget,
            ).unwrap());
        }
        for (bar, folded) in bars.iter_mut().zip(&mut accepted) {
            let bytes = bar.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap();
            let committed = budget.committed();
            match bar.fold_bar(&input, 0, &mut budget) {
                Ok(_) => {
                    *folded = true;
                    assert_eq!(bar.bars().unwrap().height(), 2);
                }
                Err(VolasError::Memory(_)) => {
                    assert_eq!(bar.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap(), bytes);
                    assert_eq!(budget.committed(), committed);
                    assert_eq!(bar.bars().unwrap().height(), 1);
                }
                Err(other) => panic!("{other}"),
            }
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
    // Layout entries and their shared owner are included in settled bytes.
    let fixed_metadata = (frame_metadata + buffer_owners) * 2 * bars.len() as i128;
    let metered_heap = live - fixed_metadata;
    assert!(metered_heap > 0 && metered_heap <= i128::from(CAP), "resident data and state heap {metered_heap}, cap {CAP}");
    assert!(budget.committed() <= u128::from(CAP));
    let retained: u128 = bars.iter()
        .map(|bar| bar.retained_bytes_in_budget(&mut budget).unwrap())
        .sum();
    assert_eq!(budget.committed(), retained);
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
    assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            fb.bars().unwrap().columns(), Some(fb.bars().unwrap().index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), RAW_BYTES);
    assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            cum.forming_bar().unwrap().bars().unwrap().columns(), Some(cum.forming_bar().unwrap().bars().unwrap().index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), RAW_BYTES);
    let tick = constant_float_bars(vec![1500 * SEC]);
    let mut fb_budget = MemoryBudget::with_cap(Some((fb.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap() + HEADROOM) as u64));
    let mut cum_budget = MemoryBudget::with_cap(Some((cum.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap() + HEADROOM) as u64));
    let FoldOutcome::Updated { row, .. } = fb.fold_bar(&tick, 0, &mut fb_budget).unwrap() else {
        panic!("expected same-period fold");
    };
    cum.append(&tick, &mut cum_budget).unwrap();
    assert_eq!(row.column("volume").unwrap().get_f64(0), 1501.0);
    let last = cum.last(&mut MemoryBudget::host_default()).unwrap().unwrap();
    assert_eq!(last.column("volume").unwrap().get_f64(0), 1501.0);
    assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            fb.bars().unwrap().columns(), Some(fb.bars().unwrap().index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), RAW_BYTES);
    assert_eq!(volas_core::DataFrame::allocated_storage_bytes_in_budget(
            cum.forming_bar().unwrap().bars().unwrap().columns(), Some(cum.forming_bar().unwrap().bars().unwrap().index()), &mut volas_core::MemoryBudget::host_default(),
        ).unwrap(), RAW_BYTES);
    assert_eq!(source.committed(), 0);
    assert_eq!(fb_budget.committed(), fb.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap());
    assert_eq!(cum_budget.committed(), cum.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap());
}

#[test]
fn single_tick_budget_threshold_is_at_most_three_tick_batch_threshold() {
    fn first_passing_cap(batch: bool) -> u64 {
        let seed = constant_float_bars((0..1500).map(|t| t * 1_000_000_000).collect());
        let spec = AggSpec::ohlcv();
        let ticks = constant_float_bars((1500..1503).map(|t| t * 1_000_000_000).collect());
        let can_fold = |cap| {
            let mut source = MemoryBudget::host_default();
            let roomy_seed = seed.slice_rows_in_budget(0, seed.height(), volas_core::SliceMode::LiveAppend, &mut volas_core::MemoryBudget::host_default()).unwrap();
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
    // Two five-column checkpoint branches, their exact sum workspaces,
    // and one row with six 8-byte values. Input operation storage is shared.
    const AGGREGATE_BYTES: u128 = 2688;
    const LAYOUT_BYTES: u128 = 5 * size_of::<(DType, volas_core::CombineOp)>() as u128
        + volas_core::materialization::state::share_bytes::<Vec<(DType, volas_core::CombineOp)>>() as u128;
    const PUBLISH_BYTES: u128 = 16_384;
    const ORIGINAL_CAP: u128 = RAW_BYTES + 2 * 2808 + PUBLISH_BYTES;
    // The draft's fine bars and aggregate, and the coarse callback output,
    // each hold their own column directory through publication.
    const DRAFT_DIRECTORIES: u128 = 3 * 5 * size_of::<Column>() as u128;
    const EXACT_CAP: u128 =
        RAW_BYTES + 2 * AGGREGATE_BYTES + LAYOUT_BYTES + DRAFT_DIRECTORIES + PUBLISH_BYTES;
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

    for cap in [EXACT_CAP - 1, EXACT_CAP, ORIGINAL_CAP - 1, ORIGINAL_CAP] {
        let mut budget = MemoryBudget::with_cap(Some(cap as u64));
        let before = spare_seed();
        let mut bar = FormingBar::from_bars(spare_seed(), TimeFrame::Day1, AggSpec::ohlcv(), &mut budget).unwrap();
        let before_ptrs = pointers(bar.bars().unwrap());
        let before_account = budget.committed();
        assert_eq!(before_account, RAW_BYTES + AGGREGATE_BYTES + LAYOUT_BYTES);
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
        if cap < EXACT_CAP {
            assert!(matches!(result, Err(VolasError::Memory(_))));
            assert_eq!(published, None);
            assert!(bar.bars().unwrap().equals(&before));
        } else {
            result.unwrap();
            assert_eq!(published, Some(1));
            assert_eq!(bar.bars().unwrap().height(), 5);
            assert_eq!(bar.last_ts(), Some(500));
            assert_eq!(bar.bars().unwrap().index().to_column().unwrap().to_f64_vec().unwrap(), [100., 200., 300., 400., 500.]);
            assert!(peak > 2808 && peak < PUBLISH_BYTES as i128, "{peak}");
        }
    }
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
                assert!(raw.equals(&fine.slice_rows_in_budget(start, fine.height(), volas_core::SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default()).unwrap()));
                assert_eq!(budget.committed(), bar.retained_bytes_in_budget(&mut MemoryBudget::host_default()).unwrap());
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

#[test]
fn same_schema_ticks_reuse_the_funded_layout_with_long_column_names() {
    const WIDTH: usize = 200;
    let fixture = |stamp, value, name_size| DataFrame::new(
        (0..WIDTH).map(|i| format!("{i:0>name_size$}")).collect(),
        (0..WIDTH).map(|_| Column::f64(vec![value])).collect(),
        Some(Index::new(None, IndexKind::Datetime(vec![stamp].into(), Tz::Utc)).unwrap()),
    ).unwrap();
    let mut allocations = Vec::new();
    for name_size in [4, 1000] {
        let mut budget = MemoryBudget::host_default();
        let mut form = FormingBar::from_bars(
            fixture(0, 1., name_size), TimeFrame::Min5, AggSpec::new(Agg::Last, []), &mut budget,
        ).unwrap();
        let next = fixture(1, 2., name_size);
        let (outcome, peak) = heap::measure_peak(|| form.fold_bar(&next, 0, &mut budget));
        let FoldOutcome::Updated { row, replaced_last_fine: false } = outcome.unwrap() else {
            panic!("expected a same-period append");
        };
        for column in row.columns() {
            assert_eq!(column.as_f64().unwrap(), [2.]);
        }
        assert_eq!(row.index().label_at(0), volas_core::Label::I64(0));
        assert_eq!(form.bars().unwrap().height(), 2);
        assert_eq!(form.last_ts(), Some(1));
        allocations.push((peak, form.reservation_bytes()));
        assert_eq!(budget.committed(), form.reservation_bytes());
    }
    // The narrow and long names have the same fixed-width directory and heap
    // peak. A duplicate String per column would add 199,200 bytes.
    assert_eq!(allocations[0], allocations[1]);
}
