//! Caller-funded storage census and atomic publication for wide live frames.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use volas_core::{CellWrite, Column, DataFrame, MemoryBudget, VolasError};
use volas_directive::LiveFrame;

struct Allocator;

thread_local! {
    static CENSUS: Cell<(bool, usize)> = const { Cell::new((false, 0)) };
}

// Thirty-three identities need 64 buckets at a seven-eighths load factor.
// Each bucket has a 32-byte identity/flags slot and a control byte. The
// mirrored control group occupies 8 or 16 bytes on the supported targets.
const TABLE_BYTES: usize = 64 * (32 + 1);

unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if (0..=5).any(|step| [8, 16].into_iter().any(|tail| layout.size() == (TABLE_BYTES << step) + tail)) {
            let refuse = CENSUS.try_with(|counter| {
                let (refuse, count) = counter.get();
                counter.set((refuse, count + 1));
                refuse
            }).unwrap_or(false);
            if refuse && [8, 16].into_iter().any(|tail| layout.size() == TABLE_BYTES + tail) {
                return std::ptr::null_mut();
            }
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Allocator = Allocator;

fn census_probe<T>(refuse: bool, op: impl FnOnce() -> T) -> (T, usize) {
    CENSUS.set((refuse, 0));
    let result = op();
    let (_, count) = CENSUS.replace((false, 0));
    (result, count)
}

fn frame(width: usize, rows: usize, shared: bool) -> DataFrame {
    let first = Column::f64(vec![0.0; rows]);
    DataFrame::new(
        (0..width).map(|column| format!("price{column}")).collect(),
        (0..width).map(|column| {
            if shared { first.clone() } else { Column::f64(vec![column as f64; rows]) }
        }).collect(),
        None,
    ).unwrap()
}

#[test]
fn census_spills_only_for_distinct_backings_and_refunds_the_table() {
    for (width, shared, distinct) in [(32, false, 32), (33, true, 1), (33, false, 33)] {
        let frame = frame(width, 3, shared);
        let mut budget = MemoryBudget::with_cap(Some(16_384));
        let (bytes, tables) = census_probe(false, || {
            DataFrame::allocated_storage_bytes_in_budget(frame.columns(), Some(frame.index()), &mut budget)
        });
        assert_eq!(bytes.unwrap(), distinct * 3 * 8);
        assert_eq!(tables, usize::from(distinct > 32));
        assert_eq!(budget.committed(), 0);
    }
}

#[test]
fn wide_cell_publication_is_atomic_on_census_refusal_on_both_ledgers() {
    for same_ledger in [true, false] {
        let mut home = MemoryBudget::with_cap(Some(1 << 20));
        let mut foreign = MemoryBudget::with_cap(Some(1 << 20));
        let mut live = LiveFrame::new(frame(33, 1, false)).unwrap();
        let initial_write = vec![CellWrite { col: 0, rows: vec![0], values: Column::f64(vec![2.0]) }];
        live.apply_cell_writes(initial_write, &mut home).unwrap();
        let home_before = home.committed();
        let budget = if same_ledger { &mut home } else { &mut foreign };
        let committed = budget.committed();
        let before = budget.transient(|scope| live.continuation(scope)).unwrap();
        let identity = live.frame().columns()[0].storage_identity();
        let writes = || vec![CellWrite { col: 0, rows: vec![0], values: Column::f64(vec![42.0]) }];
        let staged = writes();
        let (error, tables) = census_probe(true, || live.apply_cell_writes(staged, budget));
        assert!(matches!(error, Err(VolasError::Memory(_))), "{error:?}");
        assert_eq!(tables, 1);
        assert_eq!(live.frame().columns()[0].get_f64(0), 2.0);
        assert_eq!(live.frame().columns()[0].storage_identity(), identity);
        assert_eq!(budget.committed(), committed);
        assert_eq!(budget.transient(|scope| live.continuation(scope)).unwrap(), before);

        live.apply_cell_writes(writes(), budget).unwrap();
        assert_eq!(live.frame().columns()[0].get_f64(0), 42.0);
        assert_eq!(live.frame().columns()[32].get_f64(0), 32.0);
        assert!(budget.committed() >= 33 * 8);
        if !same_ledger {
            assert!(home_before >= 33 * 8);
            assert_eq!(home.committed(), 0);
        }
    }
}

#[test]
fn wide_append_and_compaction_retry_after_census_refusal() {
    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    let input = frame(33, 1, false);
    let mut live = LiveFrame::new(frame(33, 4, false)).unwrap();
    let identity = live.frame().columns()[0].storage_identity();
    let (append, _) = census_probe(true, || live.append_rows(&input, &mut budget));
    assert!(matches!(append, Err(VolasError::Memory(_))));
    assert_eq!(live.height(), 4);
    assert_eq!(live.frame().columns()[0].storage_identity(), identity);
    assert_eq!(budget.committed(), 0);
    live.append_rows(&input, &mut budget).unwrap();
    assert_eq!(live.height(), 5);

    let before = budget.committed();
    let (compact, _) = census_probe(true, || live.compact_to(2, &mut budget));
    assert!(matches!(compact, Err(VolasError::Memory(_))));
    assert_eq!(live.origin(), 0);
    assert_eq!(live.height(), 5);
    assert_eq!(budget.committed(), before);
    live.compact_to(2, &mut budget).unwrap();
    assert_eq!(live.origin(), 3);
    assert_eq!(live.height(), 2);
    assert_eq!(live.frame().columns()[32].as_f64().unwrap(), &[32.0, 32.0]);
}


#[test]
fn a_large_census_grows_one_table_and_keeps_the_result_transitory() {
    let data = frame(1025, 2, false);
    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    let (bytes, tables) = census_probe(false, || {
        DataFrame::allocated_storage_bytes_in_budget(data.columns(), Some(data.index()), &mut budget)
    });
    assert_eq!(bytes.unwrap(), 1025 * 2 * 8);
    assert_eq!(tables, 6, "the single table grows from 64 to 2048 buckets");
    assert_eq!(budget.committed(), 0);
}

#[test]
fn raw_checkpoint_leaf_census_is_funded_before_its_record_is_admitted() {
    use volas_directive::live::Checkpoint;

    let live = LiveFrame::new(frame(33, 2, false)).unwrap();
    let raw = || {
        let leaf = frame(33, 1, false);
        leaf.names().iter().cloned().zip(leaf.columns().iter().cloned()).collect()
    };
    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    let binding = live.checkpoint_binding("fixture".into(), Default::default(), 0, 1).unwrap();
    let first = raw();
    let (refused, tables) = census_probe(true, || Checkpoint::with_raw_in(binding.clone(), first, &mut budget));
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert_eq!(tables, 1);
    assert_eq!(budget.committed(), 0);
    let point = Checkpoint::with_raw_in(binding, raw(), &mut budget).unwrap();
    assert_eq!(point.raw_rows, 1);
    assert_eq!(point.raw.len(), 33);
    assert_eq!(point.raw[32].1.as_f64().unwrap(), &[32.0]);
    assert_eq!(live.height(), 2);
}

#[test]
fn wide_refresh_on_a_foreign_ledger_preserves_the_stale_cache_on_refusal() {
    let mut home = MemoryBudget::with_cap(Some(1 << 20));
    let mut foreign = MemoryBudget::with_cap(Some(1 << 20));
    let mut live = LiveFrame::new(frame(33, 4, false)).unwrap();
    let name = "average";
    let node = volas_directive::bind_live_frame(&live, &volas_directive::parse("ma:2@price0").unwrap()).unwrap();
    live.install_computed(name, node, Default::default(), &mut home).unwrap();
    live.append_rows(&frame(33, 1, false), &mut home).unwrap();
    let continuation = home.transient(|scope| live.continuation(scope)).unwrap();
    let storage = live.frame().column(name).unwrap().storage_identity();
    let (refused, tables) = census_probe(true, || live.refresh_cached(Some(name), &mut foreign));
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert!(tables > 0);
    assert_eq!(foreign.committed(), 0);
    assert_eq!(live.frame().column(name).unwrap().storage_identity(), storage);
    assert_eq!(home.transient(|scope| live.continuation(scope)).unwrap(), continuation);
    assert!(live.has_stale_computed());
    live.refresh_cached(Some(name), &mut foreign).unwrap();
    assert!(!live.has_stale_computed());
    assert!(live.frame().column(name).unwrap().is_valid(4));
    assert_eq!(live.frame().column(name).unwrap().get_f64(4), 0.0);
}

#[test]
fn a_ninth_checkpoint_requires_caller_workspace_before_append_or_write() {
    let mut home = MemoryBudget::with_cap(Some(1 << 20));
    let name = "ema:2";
    let data = |rows| DataFrame::new(
        vec!["close".into()], vec![Column::f64(vec![2.0; rows])], None,
    ).unwrap();
    let mut source = LiveFrame::new(data(4609)).unwrap();
    let ast = volas_directive::bind_live_frame(&source, &volas_directive::parse(name).unwrap()).unwrap();
    source.install_computed(name, ast, Default::default(), &mut home).unwrap();
    let anchors = source.computed_anchors_ref(name).unwrap();
    for end in (512..=4608).step_by(512) {
        let point = anchors.nearest(end - 1).unwrap();
        assert_eq!(point.at, end - 1);
        assert_eq!(point.binding().covered, 0..end);
    }
    let home_bytes = home.committed();
    let mut tight = MemoryBudget::with_cap(Some(0));
    let err = source.retained_bytes_in(&mut tight).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(message) if message.contains("checkpoint allocation identities")), "{err:?}");
    let snapshot = home.transient(|scope| source.continuation(scope)).unwrap();
    let input = data(1);
    let err = source.append_rows(&input, &mut tight).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(message) if message.contains("checkpoint allocation identities")), "{err:?}");
    let err = source.apply_cell_writes(vec![
        CellWrite { col: 0, rows: vec![4608], values: Column::f64(vec![4.0]) },
    ], &mut tight).unwrap_err();
    assert!(matches!(&err, VolasError::Memory(message) if message.contains("checkpoint allocation identities")), "{err:?}");
    assert_eq!(tight.committed(), 0);
    assert_eq!(home.committed(), home_bytes);
    assert_eq!(home.transient(|scope| source.continuation(scope)).unwrap(), snapshot);
    assert_eq!(source.frame().column("close").unwrap().get_f64(4608).to_bits(), 2.0_f64.to_bits());
    source.append_rows(&input, &mut home).unwrap();
    source.refresh_cached(Some(name), &mut home).unwrap();
    let output = source.frame().column(name).unwrap();
    assert_eq!(output.len(), 4610);
    assert!(output.is_valid(4609));
    assert_eq!(output.get_f64(4609).to_bits(), 2.0_f64.to_bits());
}
