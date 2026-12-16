use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use volas_core::{CellWrite, Column, DataFrame, MemoryBudget, SliceMode, VolasError};
use volas_compute::IndicatorOptions;
use volas_directive::live::LiveFrame;
use volas_directive::parse;

struct ByteCounter;
static ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: ByteCounter = ByteCounter;

fn record(bytes: usize) {
    if ENABLED.load(Ordering::Relaxed) {
        ALLOC_BYTES.fetch_add(bytes, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for ByteCounter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        System.realloc(ptr, layout, size)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

fn reference_preview(
    live: &LiveFrame,
    writes: &[CellWrite],
    row: usize,
) -> volas_core::Result<DataFrame> {
    let mut staged = live.frame().try_clone()?;
    let non_empty: Vec<CellWrite> = writes
        .iter()
        .filter(|w| !w.rows.is_empty())
        .cloned()
        .collect();
    if !non_empty.is_empty() {
        staged.check_writes(non_empty, &mut MemoryBudget::host_default())?.land();
    }
    let written = |j: usize| writes.iter().any(|w| !w.rows.is_empty() && w.col == j);
    let kept: Vec<String> = staged
        .names()
        .iter()
        .enumerate()
        .filter(|&(j, n)| !live.is_computed(n) || written(j))
        .map(|(_, n)| n.clone())
        .collect();
    let sub = staged.select(&kept)?;
    sub.slice_rows_in_budget(row, row + 1, SliceMode::ReadOnly, &mut volas_core::MemoryBudget::host_default())
}

fn build_frame(height: usize) -> LiveFrame {
    let close: Vec<f64> = (0..height).map(|i| 100.0 + i as f64).collect();
    let vol: Vec<i64> = (0..height).map(|i| (i as i64) * 10).collect();
    let tag: Vec<String> = (0..height)
        .map(|i| {
            if i % 2 == 0 {
                "even".to_string()
            } else {
                "odd".to_string()
            }
        })
        .collect();
    let df = DataFrame::new(
        vec!["close".into(), "vol".into(), "tag".into()],
        vec![Column::f64(close), Column::i64(vol), Column::str(tag)],
        None,
    )
    .unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    let ast = (*parse("ema:3").unwrap()).clone();
    live.install_computed(
        "ema:3",
        ast,
        IndicatorOptions::default(),
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    live
}

fn measure_preview_bytes(live: &LiveFrame, writes: &[CellWrite], row: usize) -> usize {
    ALLOC_BYTES.store(0, Ordering::Relaxed);
    ENABLED.store(true, Ordering::Relaxed);
    let preview = live.preview_data_row_after_in(writes.to_vec(), row, &mut volas_core::MemoryBudget::host_default()).unwrap();
    ENABLED.store(false, Ordering::Relaxed);
    let bytes = ALLOC_BYTES.load(Ordering::Relaxed);
    assert_eq!(preview.height(), 1);
    bytes
}

fn assert_frames_equal(actual: &DataFrame, expected: &DataFrame) {
    assert_eq!(actual.names(), expected.names());
    assert_eq!(actual.height(), expected.height());
    for (a, e) in actual.columns().iter().zip(expected.columns()) {
        assert!(a.equals(e), "column mismatch: actual={a:?}, expected={e:?}");
    }
}

#[test]
fn preview_data_row_after_matches_full_clone_and_allocates_o_width() {
    let live = build_frame(16);
    let last = live.frame().height() - 1;

    // 1. Mix of writes: direct write, duplicate row write (last wins), broadcast scalar, string write.
    let mix_a = vec![
        CellWrite {
            col: 0,
            rows: vec![0, last, last],
            values: Column::f64(vec![1.0, 200.0, 300.0]),
        },
        CellWrite {
            col: 1,
            rows: vec![last],
            values: Column::i64(vec![999]),
        },
        CellWrite {
            col: 2,
            rows: vec![2, last],
            values: Column::str(vec!["updated".to_string()]),
        },
    ];
    assert_frames_equal(
        &live.preview_data_row_after_in(mix_a.clone(), last, &mut volas_core::MemoryBudget::host_default()).unwrap(),
        &reference_preview(&live, &mix_a, last).unwrap(),
    );

    // 2. Write to a computed column promotes it into data columns in the preview.
    let mix_b = vec![
        CellWrite {
            col: 3,
            rows: vec![last],
            values: Column::f64(vec![42.5]),
        },
        CellWrite {
            col: 0,
            rows: vec![],
            values: Column::f64(vec![]),
        },
    ];
    assert_frames_equal(
        &live.preview_data_row_after_in(mix_b.clone(), last, &mut volas_core::MemoryBudget::host_default()).unwrap(),
        &reference_preview(&live, &mix_b, last).unwrap(),
    );

    // 3. Lossless i64 -> f64 write and write that does not touch the previewed row.
    let mix_c = vec![
        CellWrite {
            col: 0,
            rows: vec![last],
            values: Column::i64(vec![777]),
        },
        CellWrite {
            col: 1,
            rows: vec![0],
            values: Column::i64(vec![123]),
        },
    ];
    assert_frames_equal(
        &live.preview_data_row_after_in(mix_c.clone(), last, &mut volas_core::MemoryBudget::host_default()).unwrap(),
        &reference_preview(&live, &mix_c, last).unwrap(),
    );

    // 4. Error parity: bad dtype on a non-previewed row is still rejected.
    let bad = vec![CellWrite {
        col: 0,
        rows: vec![0],
        values: Column::str(vec!["bad".to_string()]),
    }];
    assert!(matches!(
        live.preview_data_row_after_in(bad.clone(), last, &mut volas_core::MemoryBudget::host_default()),
        Err(VolasError::DType(_))
    ));

    // 5. Allocation must be O(width), not O(height): 50_000 rows must not allocate O(height) bytes.
    let small = build_frame(100);
    let large = build_frame(50_000);
    let small_writes = vec![CellWrite {
        col: 0,
        rows: vec![99],
        values: Column::f64(vec![555.0]),
    }];
    let large_writes = vec![CellWrite {
        col: 0,
        rows: vec![49_999],
        values: Column::f64(vec![555.0]),
    }];
    let small_bytes = measure_preview_bytes(&small, &small_writes, 99);
    let large_bytes = measure_preview_bytes(&large, &large_writes, 49_999);
    assert!(
        large_bytes <= small_bytes + 4096,
        "preview_data_row_after must allocate O(width), not O(height): small={small_bytes}B, large={large_bytes}B"
    );
}
