use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_core::{Column, DType, DataFrame, VolasError};
use volas_directive::live::{
    GenerationSpan, History, LiveContinuation, LiveFrame, Reach, SourceGeneration, SourceHistory,
};
use volas_directive::parse;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static TOTAL: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static REFUSED: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

struct Counting;

fn record(bytes: usize) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        TOTAL.with(|v| {
            let (calls, size) = v.get();
            v.set((calls + 1, size + bytes));
        });
    }
}

fn refuse(size: usize, align: usize) -> bool {
    REFUSED
        .try_with(|target| {
            if target.get() == Some((size, align)) {
                target.set(None);
                true
            } else {
                false
            }
        })
        .unwrap_or(false)
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        if refuse(layout.size(), layout.align()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        if refuse(layout.size(), layout.align()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        if refuse(size, layout.align()) {
            return std::ptr::null_mut();
        }
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn measure<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    TOTAL.with(|v| v.set((0, 0)));
    ACTIVE.with(|v| v.set(true));
    let out = f();
    ACTIVE.with(|v| v.set(false));
    let (calls, bytes) = TOTAL.with(Cell::get);
    (out, calls, bytes)
}

fn refuse_next_layout<T>(size: usize, align: usize, f: impl FnOnce() -> T) -> (T, bool) {
    assert!(REFUSED
        .with(|target| target.replace(Some((size, align))))
        .is_none());
    let result = f();
    let fired = REFUSED.with(|target| target.replace(None)).is_none();
    (result, fired)
}

fn rolling_frame() -> LiveFrame {
    let mut frame = LiveFrame::new(
        DataFrame::new(
            vec!["price".into(), "ma".into()],
            vec![
                Column::f64(vec![5., 7., 11.]),
                Column::f64(vec![5., 6., 9.]),
            ],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    role_fixtures::publish_fixture(&mut frame,
            "ma",
            (*parse("price").unwrap()).clone(),
            Reach {
                lookback: 1,
                resume: 0,
                continuation: 1,
                history: History::Window,
            })
        .unwrap();
    frame
}

#[test]
fn selection_reports_a_refused_shared_slab_before_exposing_its_columns() {
    let frame = rolling_frame();
    // Two visible values and one preceding raw value share one 24-byte slab.
    let (result, fired) = refuse_next_layout(24, 8, || frame.slice_rows(1, 2, &mut volas_core::MemoryBudget::host_default()));
    assert!(fired);
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(
        frame.frame().column("price").unwrap().as_f64().unwrap(),
        &[5., 7., 11.]
    );
    let (selected, _, _) = measure(|| frame.slice_rows(1, 2, &mut volas_core::MemoryBudget::host_default()).unwrap());
    assert_eq!((selected.height(), selected.lead_rows()), (1, 1));
}

#[test]
fn selection_reports_a_refused_older_lead_after_reserving_visible_values() {
    let first = rolling_frame().slice_rows(1, 3, &mut volas_core::MemoryBudget::host_default()).unwrap();
    // Refuse the 8-byte older one-row lead allocation after visible values are reserved.
    let (result, fired) = refuse_next_layout(8, 8, || first.slice_rows(0, 2, &mut volas_core::MemoryBudget::host_default()));
    assert!(fired);
    assert!(matches!(result, Err(VolasError::Memory(_))));
    assert_eq!(
        first.frame().column("price").unwrap().as_f64().unwrap(),
        &[7., 11.]
    );
    let selected = first.slice_rows(0, 2, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!((selected.origin(), selected.lead_rows()), (1, 1));
}

#[test]
fn lead_uses_dtype_specific_missing_cells_for_columns_without_history() {
    let frame = LiveFrame::new(
        DataFrame::new(
            vec![
                "held".into(),
                "price".into(),
                "instant".into(),
                "tag".into(),
            ],
            vec![
                Column::i64(vec![4]),
                Column::f32(vec![0.25]),
                Column::datetime(vec![42]).unwrap(),
                Column::str(vec!["é".into()]),
            ],
            None,
        )
        .unwrap(),
    )
    .unwrap()
    .with_continuation(
        LiveContinuation {
            source_history: SourceHistory {
                spans: vec![GenerationSpan {
                    rows: 0..2,
                    generation: SourceGeneration::from_words([0, 0, 1]).unwrap(),
                }],
            },
            origin: 1,
            stale_by_write: false,
            lead_rows: 1,
            lead: vec![("held".into(), Column::i64(vec![2]))],
            computed: vec![],
        },
        |_| unreachable!(),
        |_, _| unreachable!(), volas_core::materialization::MemoryReservation::untracked(), &mut volas_core::MemoryBudget::host_default()
    )
    .unwrap();

    let led = frame.led_in(&frame, 1, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert_eq!(led.origin(), 0);
    assert_eq!(
        led.frame().column("held").unwrap().as_i64().unwrap(),
        &[2, 4]
    );
    let price = led.frame().column("price").unwrap();
    assert_eq!(price.dtype(), DType::F32);
    assert!(!price.is_valid(0) && price.is_valid(1));
    assert_eq!(price.get_f64(1), 0.25);
    let instant = led.frame().column("instant").unwrap();
    assert!(!instant.is_valid(0) && instant.is_valid(1));
    assert_eq!(instant.as_datetime().unwrap()[1], 42);
    let tag = led.frame().column("tag").unwrap();
    assert!(!tag.is_valid(0));
    assert!(tag.is_valid(1));
    assert_eq!((tag.str_at(0), tag.str_at(1)), (Some(""), Some("é")));
}

#[path = "support/checkpoints.rs"]
mod role_fixtures;

#[test]
fn a_failed_final_list_slice_does_not_install_the_new_cache() {
    use volas_core::MemoryBudget;
    use volas_directive::live::{ServiceError, WindowState};

    let labels = vec!["a".to_owned(), "b".to_owned(), "s".repeat(101), "t".repeat(136)];
    let base = DataFrame::new(
        vec!["close".into(), "tag".into()],
        vec![Column::f64(vec![1.0, 0.0, 4.0, 4.0]), Column::str(labels.clone())],
        None,
    ).unwrap();
    let names = ["repeat:2@close".to_owned(), "tag".to_owned()];
    let mut budget = MemoryBudget::with_cap(Some(64 * 1024));
    let mut live = LiveFrame::new(base.try_clone().unwrap()).unwrap();
    live.install_window(WindowState::new(2, 2).unwrap(), &mut budget).unwrap();
    let before = budget.committed();
    let history = live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap();
    let payload = labels[2].len() + labels[3].len();
    let (result, fired) = refuse_next_layout(payload, align_of::<u8>(), || {
        live.project_columns(&names, None, &mut budget)
    });
    assert!(fired, "the final string buffer must exercise the allocation refusal");
    assert!(matches!(result, Err(ServiceError::Core(VolasError::Memory(_)))));
    assert!(live.frame().equals(&base));
    assert_eq!(live.continuation(&mut volas_core::MemoryBudget::host_default()).unwrap(), history);
    assert_eq!(budget.committed(), before);
    assert!(!live.is_computed(&names[0]));

    let (projected, changed) = live.project_columns(&names, None, &mut budget).unwrap();
    assert!(changed && live.is_computed(&names[0]));
    assert_eq!(projected.height(), 2);
    assert_eq!(projected.column(&names[0]).unwrap().as_bool().unwrap(), &[false, true]);
    assert!(projected.column("tag").unwrap().equals(&Column::str(labels[2..].to_vec())));
    assert_eq!(budget.committed(), live.retained_bytes_in(&mut volas_core::MemoryBudget::host_default()).unwrap());
}

#[test]
fn a_refused_cached_projection_leaves_the_cursor_and_shared_columns_unchanged() {
    use volas_core::{MemoryBudget, VolasError};
    use volas_directive::live::ServiceError;

    let names: Vec<_> = (0..36).map(|pos| format!("v{pos}")).collect();
    let payload = Column::f64(vec![2.0, 4.0, 6.0]);
    let source = DataFrame::new(names.clone(), vec![payload; 36], None).unwrap();
    let mut home = MemoryBudget::host_default();
    let mut live = LiveFrame::new(source.clone()).unwrap();
    let cache = "ema:2@v0";
    live.install_computed(cache, volas_directive::bind_live_frame(&live, &parse(cache).unwrap()).unwrap(), Default::default(), &mut home).unwrap();
    live.append_rows(&DataFrame::new(names.clone(), vec![Column::f64(vec![8.0]); 36], None).unwrap(), &mut home).unwrap();

    let snapshot = home.transient(|scope| live.continuation(scope)).unwrap();
    let old_column = live.frame().column(cache).unwrap().clone();
    let want = [cache.to_owned(), "v35".to_owned()];
    let mut tight = MemoryBudget::with_cap(Some(0));
    let result = live.project_columns(&want, None, &mut tight);
    assert!(matches!(result, Err(ServiceError::Core(VolasError::Memory(_)))));
    assert_eq!(tight.committed(), 0);
    assert_eq!(home.transient(|scope| live.continuation(scope)).unwrap(), snapshot);
    assert!(live.frame().column(cache).unwrap().equals(&old_column));

    let (table, published) = live.project_columns(&want, None, &mut home).unwrap();
    assert!(published);
    assert_eq!(table.names(), &want);
    assert_eq!(table.column("v35").unwrap().as_f64().unwrap(), &[2.0, 4.0, 6.0, 8.0]);
    let ema = table.column(cache).unwrap();
    assert!(ema.is_valid(3));
    assert_eq!(ema.get_f64(3).to_bits(), 7.0_f64.to_bits());
}
