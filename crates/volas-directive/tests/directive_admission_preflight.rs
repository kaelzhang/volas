//! Boundary tests pinning refused-before-allocation memory admission for
//! lead-history joins, tail compaction, cached directive installation/refresh,
//! and one-shot directive execution.

mod support;

use volas_compute::IndicatorOptions;
use volas_core::materialization::{AllocLayout, BufferLayout, Utf8BufferLayout, VecLayout};
use volas_core::{CellWrite, Column, DataFrame, Index, IndexKind, MemoryBudget, VolasError};
use volas_directive::live::{FrameEdit, LiveFrame};
use volas_directive::{bind_live_frame, execute_in, parse, ServiceError};

fn str_col(rows: &[&str]) -> Column {
    Column::str(rows.iter().map(|s| (*s).to_string()).collect())
}

fn shared_string_frame(nrows: usize, ncols: usize, string_col: Column) -> LiveFrame {
    let close = Column::f64((1..=nrows).map(|i| i as f64).collect());
    let mut names = Vec::with_capacity(ncols + 1);
    let mut cols = Vec::with_capacity(ncols + 1);
    names.push("close".to_string());
    cols.push(close);
    for i in 0..ncols {
        names.push(format!("str_{i}"));
        cols.push(string_col.clone());
    }
    let df = DataFrame::new(names, cols, None).unwrap();
    LiveFrame::new(df).unwrap()
}

fn install(live: &mut LiveFrame, expr: &str, budget: &mut MemoryBudget) -> Result<(), ServiceError> {
    let ast = bind_live_frame(live, &parse(expr).unwrap()).unwrap();
    live.install_computed(expr, ast, IndicatorOptions::default(), budget)
}

#[test]
fn lead_before_shared_strings_refused_before_allocating() {
    let cell = "a".repeat(8192);
    let nrows = 10;
    let ncols = 32;
    let mut rows = vec![cell.as_str(); nrows - 1];
    rows.push("");
    let s = str_col(&rows);
    let mut live = shared_string_frame(nrows, ncols, s);
    let mut setup = MemoryBudget::tracked();
    install(&mut live, "ma:4", &mut setup).unwrap();

    // 3 lead rows * 8192 bytes * 32 cols = 786_432 bytes (+ offsets).
    // Cap fits 4 columns (~100 KiB), well under 32 columns, so without summed
    // preflight `extended_from_frame` would allocate ~4 columns before refusing.
    let cap = 128 * 1024;
    let (tight_handle, mut tight) = support::capped_budget(cap);
    let err = live
        .slice_rows(nrows - 1, nrows, &mut tight)
        .err()
        .expect("expected MemoryError");
    assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))), "{err:?}");
    let report = tight_handle.report();
    assert_eq!(report.committed_bytes, 0);
    assert!(report.refusal_count >= 1);
    // Refused at the combined slice+lead preflight before allocating any column.
    assert_eq!(report.peak_committed_bytes, 0);
}

#[test]
fn copied_rows_slice_plus_lead_refused_before_allocating() {
    let cell = "a".repeat(8192);
    let nrows = 10;
    let ncols = 16;
    let s = str_col(&vec![cell.as_str(); nrows]);
    let mut live = shared_string_frame(nrows, ncols, s);
    let mut setup = MemoryBudget::tracked();
    install(&mut live, "ma:4", &mut setup).unwrap();

    // Visible 4-row slice: ~524 KiB; 3-row lead: ~393 KiB; combined: ~917 KiB.
    // Cap = 750 KiB fits each alone, but not both together.
    let cap = 750 * 1024;
    let (tight_handle, mut tight) = support::capped_budget(cap);
    let err = live
        .slice_rows(4, 8, &mut tight)
        .err()
        .expect("expected MemoryError");
    assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))), "{err:?}");
    let report = tight_handle.report();
    assert_eq!(report.committed_bytes, 0);
    assert!(report.refusal_count >= 1);
    // Must refuse BEFORE slicing the visible 4-row frame.
    assert_eq!(report.peak_committed_bytes, 0);
}

#[test]
fn compact_tail_lead_before_bytes_refused_atomically_before_allocating() {
    let big = "a".repeat(16_384);
    let nrows = 12;
    let ncols = 32;
    let mut rows = vec![""; nrows];
    rows[5] = big.as_str();
    let s = str_col(&rows);
    let mut live = shared_string_frame(nrows, ncols, s);
    let mut setup = MemoryBudget::tracked();
    install(&mut live, "ma:5@close", &mut setup).unwrap();

    // Kept tail [6..12] holds empty strings; 4-row lead [2..6] includes row 5's
    // 16 KiB string * 32 cols = 512 KiB. Cap fits 4 columns (~128 KiB) + existing
    // frame admission, so refusal must happen before allocating lead columns.
    let base_bytes = live.frame().admit_storage_bytes() as u64;
    let cap = base_bytes + 128 * 1024;
    let (tight_handle, mut tight) = support::capped_budget(cap);
    let err = live.compact_to(6, &mut tight).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "{err:?}");
    let report = tight_handle.report();
    assert_eq!(report.committed_bytes, 0);
    assert!(report.refusal_count >= 1);
    assert!(
        report.peak_committed_bytes <= u128::from(base_bytes) + 4096,
        "allocated before lead preflight refusal: peak={} base={}",
        report.peak_committed_bytes,
        base_bytes
    );
    // LiveFrame state unchanged.
    assert_eq!(live.height(), nrows);
    assert_eq!(live.origin(), 0);
}

#[test]
fn lead_trimmed_drop_and_writes_refused_atomically_before_allocating() {
    let cell = "a".repeat(8192);
    let nrows = 10;
    let ncols = 32;
    let mut rows = vec![cell.as_str(); nrows - 1];
    rows.push("");
    let s = str_col(&rows);
    let mut live = shared_string_frame(nrows, ncols, s);
    let mut setup = MemoryBudget::tracked();
    install(&mut live, "ma:4", &mut setup).unwrap();
    install(&mut live, "ma:7", &mut setup).unwrap();

    // ma:7 needs 6 lead rows (2 * 6 >= 10), so the tail slice shares lead zero-copy.
    let mut sub = live.slice_rows(nrows - 1, nrows, &mut setup).unwrap();
    let before = sub.frame().column("ma:7").unwrap().get_f64(0);
    let ma_pos = sub.frame().column_pos("ma:7").unwrap();
    let shared_lead_bytes = BufferLayout::<f64>::new(nrows).exact_bytes().unwrap()
        + Utf8BufferLayout::new(nrows, (nrows - 1) * 8192)
            .exact_bytes()
            .unwrap();
    let base_bytes = (sub.frame().admit_storage_bytes() + shared_lead_bytes) as u64;

    // 1. drop(["ma:7"]) trims lead from 6 -> 3 rows (~768 KiB). Cap allows ~128 KiB extra.
    let cap = base_bytes + 128 * 1024;
    let (tight_drop_handle, mut tight_drop) = support::capped_budget(cap);
    let err = sub
        .edit(FrameEdit::DropColumns(&["ma:7"]), &mut tight_drop)
        .err()
        .expect("expected MemoryError");
    assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))), "{err:?}");
    let report = tight_drop_handle.report();
    assert_eq!(report.committed_bytes, 0);
    assert!(report.refusal_count >= 1);

    // 2. assign_column("ma:7", [0.0]) refuses atomically without demoting ma:7.
    let (tight_assign_handle, mut tight_assign) = support::capped_budget(cap);
    let err = sub
        .assign_column("ma:7", Column::f64(vec![0.0]), &mut tight_assign)
        .unwrap_err();
    assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))), "{err:?}");
    assert_eq!(tight_assign_handle.report().committed_bytes, 0);
    assert!(sub.is_computed("ma:7"));
    assert_eq!(sub.frame().column("ma:7").unwrap().get_f64(0), before);

    // 3. write_cells on ma:7 refuses atomically without demoting ma:7.
    let (tight_cell_handle, mut tight_cell) = support::capped_budget(cap);
    let write = CellWrite {
        col: ma_pos,
        rows: vec![0],
        values: Column::f64(vec![0.0]),
    };
    let err = sub.write_cells(&[write], &mut tight_cell).unwrap_err();
    assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))), "{err:?}");
    assert_eq!(tight_cell_handle.report().committed_bytes, 0);
    assert!(sub.is_computed("ma:7"));
    assert_eq!(sub.frame().column("ma:7").unwrap().get_f64(0), before);
}

#[test]
fn lead_export_and_joined_refresh_refused_before_allocating() {
    let cell = "a".repeat(8192);
    let nrows = 10;
    let ncols = 32;
    let mut rows = vec![cell.as_str(); nrows - 1];
    rows.push("");
    let s = str_col(&rows);
    let mut live = shared_string_frame(nrows, ncols, s);
    let mut setup = MemoryBudget::tracked();
    install(&mut live, "ma:7", &mut setup).unwrap();

    // Tail slice shares 6 lead rows zero-copy.
    let mut sub = live.slice_rows(nrows - 1, nrows, &mut setup).unwrap();

    // 1. encode_continuation exports sliced lead (~1.5 MiB). Cap = 128 KiB.
    let (tight_export_handle, mut tight_export) = support::capped_budget(128 * 1024);
    let err = sub
        .encode_continuation(&mut tight_export)
        .err()
        .expect("expected MemoryError");
    assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))), "{err:?}");
    let report = tight_export_handle.report();
    assert_eq!(report.committed_bytes, 0);
    assert!(report.refusal_count >= 1);
    assert!(
        report.peak_committed_bytes < 48 * 1024,
        "lead export allocated before preflight refusal: peak={}",
        report.peak_committed_bytes
    );

    // 2. Write close[0] = 99.0, then refresh ma:7 (joins lead + frame = ~1.5 MiB).
    let close_pos = sub.frame().column_pos("close").unwrap();
    sub.write_cells(
        &[CellWrite {
            col: close_pos,
            rows: vec![0],
            values: Column::f64(vec![99.0]),
        }],
        &mut setup,
    )
    .unwrap();
    let (tight_refresh_handle, mut tight_refresh) = support::capped_budget(128 * 1024);
    let err = sub.refresh_cached(Some("ma:7"), &mut tight_refresh).unwrap_err();
    assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))), "{err:?}");
    let report = tight_refresh_handle.report();
    assert_eq!(report.committed_bytes, 0);
    assert!(report.refusal_count >= 1);
    assert!(
        report.peak_committed_bytes < 48 * 1024,
        "lead joined refresh allocated before preflight refusal: peak={}",
        report.peak_committed_bytes
    );
}

#[test]
fn unbacked_range_anchor_heavy_refused_before_marks_allocated() {
    let n = 1usize << 40;
    let index = Index::new(None, IndexKind::Range { start: 0, len: n }).unwrap();
    let df = DataFrame::new(vec![], vec![], Some(index)).unwrap();
    let mut live = LiveFrame::new(df).unwrap();

    for expr in ["rsi:5@(1)", "ema:5@(1)", "ma:5@(ema:5@(1))"] {
        let (handle, mut budget) = support::tracked_budget();
        let err = install(&mut live, expr, &mut budget).unwrap_err();
        assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))), "{expr}: {err:?}");
        let msg = err.to_string();
        assert!(msg.contains("cannot reserve"), "{expr}: {msg}");
        assert!(msg.contains("directive output"), "{expr}: {msg}");
        assert!(msg.contains("physical memory"), "{expr}: {msg}");
        let report = handle.report();
        assert_eq!(report.committed_bytes, 0, "{expr}");
        assert!(
            report.peak_committed_bytes <= 1024,
            "{expr}: allocated before directive output preflight: peak={}",
            report.peak_committed_bytes
        );
        assert!(report.refusal_count >= 1, "{expr}");
        assert_eq!(live.width(), 0, "{expr} mutated live frame on refusal");
    }
}

#[test]
fn combined_half_cap_cached_and_exec_refused_before_allocating() {
    let n = 8192usize;
    let index = Index::new(None, IndexKind::Range { start: 0, len: n }).unwrap();
    let df = DataFrame::new(vec![], vec![], Some(index)).unwrap();
    let mut live = LiveFrame::new(df.clone()).unwrap();

    // Fits one f64 column buffer with room to spare, but NOT two.
    let cap = (2 * BufferLayout::<f64>::new(n).exact_bytes().unwrap() - 1) as u64;
    for expr in [
        "ema:5@(1)",
        "ma:5@(1)",
        "avgprice@(1),(1),(1),(1)",
        "ma:5@(ema:5@(1))",
        "ma:5@(mavp:2,3,1@(1),(2))",
    ] {
        let (cache_handle, mut cache_budget) = support::capped_budget(cap);
        let err = install(&mut live, expr, &mut cache_budget).unwrap_err();
        assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))), "cache {expr}: {err:?}");
        let msg = err.to_string();
        assert!(msg.contains("cannot reserve"), "cache {expr}: {msg}");
        assert!(msg.contains("directive output"), "cache {expr}: {msg}");
        let report = cache_handle.report();
        assert_eq!(report.committed_bytes, 0, "cache {expr}");
        assert!(
            report.peak_committed_bytes <= 1024,
            "cache {expr}: allocated before directive output preflight: peak={}",
            report.peak_committed_bytes
        );
        assert!(report.refusal_count >= 1, "cache {expr}");
        assert_eq!(live.width(), 0, "cache {expr} mutated frame");

        let (exec_handle, mut exec_budget) = support::capped_budget(cap);
        let ast = parse(expr).unwrap();
        let err = execute_in(&df, &ast, IndicatorOptions::default(), &mut exec_budget).unwrap_err();
        assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))), "exec {expr}: {err:?}");
        let msg = err.to_string();
        assert!(msg.contains("cannot reserve"), "exec {expr}: {msg}");
        assert!(msg.contains("literal values"), "exec {expr}: {msg}");
        let report = exec_handle.report();
        assert_eq!(report.committed_bytes, 0, "exec {expr}");
        assert_eq!(report.peak_committed_bytes, 0, "exec {expr}");
        assert!(report.refusal_count >= 1, "exec {expr}");
    }
}

#[test]
fn distinct_scalar_operands_mavp_refused_before_materializing_literals() {
    let n = 4096usize;
    let index = Index::new(None, IndexKind::Range { start: 0, len: n }).unwrap();
    let df = DataFrame::new(vec![], vec![], Some(index)).unwrap();
    // Fits 2 f64 column buffers, does NOT fit 2 distinct literals + 1 output.
    let cap = (3 * BufferLayout::<f64>::new(n).exact_bytes().unwrap() - 1) as u64;
    let (handle, mut budget) = support::capped_budget(cap);
    let ast = parse("mavp:2,3,1@(1),(2)").unwrap();
    let err = execute_in(&df, &ast, IndicatorOptions::default(), &mut budget).unwrap_err();
    assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))), "{err:?}");
    let msg = err.to_string();
    assert!(msg.contains("literal values"), "{msg}");
    let report = handle.report();
    assert_eq!(report.committed_bytes, 0);
    assert!(report.refusal_count >= 1);
}

#[test]
fn multi_column_lead_join_counts_owner_headers_upfront() {
    let nrows = 20usize;
    let ncols = 32usize;
    let mut names = Vec::with_capacity(ncols + 1);
    let mut cols = Vec::with_capacity(ncols + 1);
    names.push("close".to_string());
    cols.push(Column::f64((1..=nrows).map(|i| i as f64).collect()));
    for i in 0..ncols {
        names.push(format!("v_{i}"));
        cols.push(Column::f64((0..nrows).map(|r| (i * nrows + r) as f64).collect()));
    }
    let df = DataFrame::new(names, cols, None).unwrap();
    let mut live = LiveFrame::new(df).unwrap();
    let mut setup = MemoryBudget::tracked();
    install(&mut live, "ma:5", &mut setup).unwrap();

    // Slicing the last row [19..20] needs 4 lead rows [15..19] across 33 data columns
    // (2 * 4 < 20, so lead is copied via join_segments_in).
    let data_cols = ncols + 1;
    let lead_rows = 4usize;
    let slice_bytes: u128 = live
        .frame()
        .columns()
        .iter()
        .map(|col| col.slice_with_spare_bytes(nrows - 1, nrows, 0))
        .sum();
    let owner_header = BufferLayout::<f64>::new(1).exact_bytes().unwrap()
        - VecLayout::<f64>::new(1).exact_bytes().unwrap();
    assert!(owner_header > 0);
    let lead_payload_only =
        (data_cols as u128) * VecLayout::<f64>::new(lead_rows).exact_bytes().unwrap();
    let lead_exact =
        (data_cols as u128) * BufferLayout::<f64>::new(lead_rows).exact_bytes().unwrap();
    assert_eq!(lead_exact - lead_payload_only, (data_cols as u128) * owner_header);

    // Cap = slice_bytes + lead payload only (short by data_cols * VEC_OWNER_BYTES):
    // must be refused upfront before slicing or materializing any column.
    let (short_handle, mut short) = support::capped_budget((slice_bytes + lead_payload_only) as u64);
    let err = live
        .slice_rows(nrows - 1, nrows, &mut short)
        .err()
        .expect("expected MemoryError when short by owner headers");
    assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))), "{err:?}");
    let report = short_handle.report();
    assert_eq!(report.committed_bytes, 0);
    assert_eq!(report.peak_committed_bytes, 0);
    assert!(report.refusal_count >= 1);
}
