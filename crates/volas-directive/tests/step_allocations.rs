use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use volas_core::{Column, DataFrame};
use volas_directive::{advance_cached_in_budget, live::LiveFrame, parse, PreparedCache};

struct Counter;
static ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static GLOBAL: Counter = Counter;

fn count() {
    if ENABLED.load(Ordering::Relaxed) {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
    }
}

// Forward every allocation unchanged to System; the counter itself never allocates.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count();
        System.realloc(ptr, layout, size)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

fn allocations(d: &str, height: usize, fresh_caller: bool) -> usize {
    let mut data: Vec<f64> = (0..height).map(|i| 100.0 + (i as f64 * 0.01).sin()).collect();
    let (d, mode) = d.split_once('|').unwrap_or((d, ""));
    if mode == "missing" { data[height - 1] = f64::NAN; }
    if mode == "tail" { data[height - 3] = f64::NAN; }
    let close = if mode == "f32" { Column::f32(data.iter().map(|v| *v as f32).collect()) }
        else { Column::f64(data.clone()) };
    let df = DataFrame::new(
        vec!["close".into(), "high".into(), "low".into(), "volume".into(), "open".into()],
        vec![
            close,
            Column::f64(data.iter().map(|v| v + 1.0).collect()),
            Column::f64(data.iter().map(|v| v - 1.0).collect()),
            Column::i64(vec![100; height]),
            Column::f64(data),
        ],
        Some(volas_core::Index::new(None, volas_core::IndexKind::Datetime(
            (0..height as i64).collect::<Vec<_>>().into(), volas_core::Tz::Utc,
        )).unwrap()),
    ).unwrap();
    let mut budget = volas_core::MemoryBudget::host_default();
    let mut frame = LiveFrame::new(df.slice_data(0, height - 2).unwrap()).unwrap();
    let node = volas_directive::bind_frame(&parse(d).unwrap(), &|name| frame.frame().has_column(name)).unwrap();
    PreparedCache::prepare_in(&frame, &node, d, 0, Default::default(), &mut budget).unwrap().publish_in(&mut frame, &mut budget).unwrap();
    frame.append_rows(&df.slice_data(height - 2, height - 1).unwrap(), &mut budget).unwrap();
    assert!(advance_cached_in_budget(&mut frame, d, &node, (height - 2, 0), None, &mut budget).unwrap().is_some());
    let mut same_budget = (!fresh_caller).then_some(budget);
    let incoming = df.slice_data(height - 1, height).unwrap();
    let expected = volas_directive::execute(&df, &node, Default::default()).unwrap();
    ALLOCS.store(0, Ordering::Relaxed);
    for _ in 0..1000 {
        let mut fresh = volas_core::MemoryBudget::host_default();
        frame.append_rows(&incoming, same_budget.as_mut().unwrap_or(&mut fresh)).unwrap();
        drop(fresh);
        ENABLED.store(true, Ordering::Relaxed);
        let step_budget = if let Some(budget) = &mut same_budget {
            budget
        } else {
            &mut volas_core::MemoryBudget::host_default()
        };
        let step = advance_cached_in_budget(&mut frame, d, &node, (height - 1, 0), None, step_budget);
        ENABLED.store(false, Ordering::Relaxed);
        assert!(step.unwrap().is_some(), "{d}");
        let value = frame.frame().column(d).unwrap().slice(height - 1, height).unwrap();
        assert!(value.equals(&expected.slice(height - 1, height).unwrap()), "{d}");
    }
    ALLOCS.load(Ordering::Relaxed)
}

// One test owns the process-wide counter; test harness threads do no measured work.
#[test]
fn single_row_allocation_budget() {
    for fresh_caller in [false, true] {
        for d in ["ema:20", "ma:20", "rsi:14", "atr:14", "ma:20,1", "ma:20,3",
            "ema:20@(close+open)", "ema:20|f32", "ema:20|missing", "crsi:3,2,5|tail",
            "close-ma:5+obv", "close>ema:5",
        ] {
            assert_eq!(allocations(d, 1000, fresh_caller), 0, "{d}, fresh caller: {fresh_caller}");
        }
        let short = allocations("ema:5@(ema:3)", 1000, fresh_caller);
        let long = allocations("ema:5@(ema:3)", 100_000, fresh_caller);
        assert_eq!(short, long, "fresh caller: {fresh_caller}");
        assert_eq!(short, 0, "fresh caller: {fresh_caller}");
    }
}
