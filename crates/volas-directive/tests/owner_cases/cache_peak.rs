use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_core::materialization::state::share_bytes;
use volas_core::{Column, DataFrame};
use volas_directive::exec::{execute};
use volas_directive::live::CheckpointBinding;
use volas_directive::parse;

struct TrackingAllocator;

static ALLOCATOR: TrackingAllocator = TrackingAllocator;

thread_local! {
    static HEAP: Cell<Option<(isize, isize)>> = const { Cell::new(None) };
}

fn account(added: usize, removed: usize) {
    let _ = HEAP.try_with(|heap| {
        if let Some((live, peak)) = heap.get() {
            let live = live + added as isize - removed as isize;
            heap.set(Some((live, peak.max(live))));
        }
    });
}

// SAFETY: Every operation forwards the original pointer and layout to System.
unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            account(layout.size(), 0);
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            account(layout.size(), 0);
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let next = unsafe { System.realloc(ptr, layout, size) };
        if !next.is_null() {
            account(size, layout.size());
        }
        next
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        account(0, layout.size());
        unsafe { System.dealloc(ptr, layout) };
    }
}

fn measure<T>(run: impl FnOnce() -> T) -> (T, usize) {
    HEAP.set(Some((0, 0)));
    let result = run();
    let (_, peak) = HEAP.replace(None).unwrap();
    (result, peak as usize)
}

fn assert_cache_peak(df: &DataFrame, expr: &str, extra: impl Fn(usize) -> usize) {
    let node = parse(expr).unwrap();
    let (uncached, full_peak) = measure(|| execute(df, &node, Default::default()).unwrap());
    let ((cached, _, _, anchors), cache_peak) = measure(|| {
        crate::owner_cases::PeriodicCapture::new(df, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default()).unwrap()
    });
    let anchor_words: usize = anchors.iter().map(|point| point.state.as_ref().unwrap().len()).sum();
    assert!(anchor_words <= df.height());
    assert_eq!(cached.len(), uncached.len());
    assert!(cached.as_f64().unwrap().iter().zip(uncached.as_f64().unwrap())
        .all(|(got, expected)| got.to_bits() == expected.to_bits()), "{expr}");
    println!("{expr}: full={full_peak}, cache={cache_peak}, anchor_words={anchor_words}");
    let extra_bytes = extra(anchor_words);
    assert!(cache_peak <= full_peak + extra_bytes,
        "{expr}: cache peak {cache_peak} exceeds full peak {full_peak} + {extra_bytes} bytes");
}

#[test]
fn wide_t3_cache_peak_has_room_beyond_its_retained_states() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        // Two seeded checkpoints, each as wide as the T3 warm-up. Constant
        // input keeps this test on the ordinary numeric path.
        let rows = 6400;
        let df = DataFrame::from_columns(Vec::new(), Vec::new(), rows).unwrap();
        assert_cache_peak(&df, "apo:2,512,8@(1)", |_| rows * 8);
    });
}

#[test]
fn wide_t3_percentage_cache_peak_has_room_beyond_its_retained_states() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let rows = 6400;
        let df = DataFrame::from_columns(Vec::new(), Vec::new(), rows).unwrap();
        assert_cache_peak(&df, "ppo:2,512,8@(1)", |_| rows * 8);
    });
}

#[test]
fn wide_stochrsi_k_cache_peak_tracks_full_recompute() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        // The two periodic points and both terminal states need a wide RSI ring.
        let rows = 4_000;
        let df = DataFrame::from_columns(Vec::new(), Vec::new(), rows).unwrap();
        assert_cache_peak(&df, "stochrsi.k:2,1800@(1)", |_| rows * 4);
    });
}

#[test]
fn late_seed_ema_cache_peak_tracks_full_recompute() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        // The long run of NA delays the observation-clock seed until the last 16 rows.
        let mut close = vec![0.0; 6400];
        close[..639].fill(100.0);
        close[6384..].fill(101.0);
        let validity = volas_core::Validity::from_valid_iter(close.len(), (0..close.len()).map(|row| !(639..6384).contains(&row))).unwrap();
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64_with(close, validity).unwrap()], None).unwrap();
        assert_cache_peak(&df, "ema:640", ema_anchor_allowance);
    });
}

#[test]
fn poisoned_seed_ema_cache_peak_tracks_full_recompute() {
    crate::test_allocation::with_allocator(&ALLOCATOR, || {
        let mut close = vec![f64::NAN; 6400];
        close[..639].fill(100.0);
        close[6384..].fill(101.0);
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64(close)], None).unwrap();
        assert_cache_peak(&df, "ema:640", ema_anchor_allowance);
    });
}

/// The cache path may exceed the full recompute only by what it retains: the
/// 11 periodic anchors' state words, one `StateShare<CheckpointBinding>` proof
/// each, and 1672 bytes of fixed anchor framing.
fn ema_anchor_allowance(anchor_words: usize) -> usize {
    1672 + anchor_words * size_of::<f64>()
        + 11 * share_bytes::<CheckpointBinding>()
        + 2 * volas_core::materialization::AdmittedWorkspace::owner_bytes() as usize
}
