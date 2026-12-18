//! Column transforms allocate their output, without whole-input temporaries.
#[path = "support/allocation.rs"]
mod allocation;
use allocation::measure;
use volas_core::column::selection::{Keep, Replacement, Selection};
use volas_core::{BinOp, CmpOp, Column, DType};

#[test]
fn group_records_budget_includes_the_live_table_and_both_record_allocations() {
    use volas_core::materialization::{hashmap_table_bytes, vec_bytes};
    use volas_core::{MemoryBudget, VolasError};

    let rows = 5_000;
    let source = Column::i32((0..rows as i32).rev().collect());
    let initial = 4_096;
    let peak = hashmap_table_bytes::<i32, usize>(initial)
        + vec_bytes::<(usize, usize, bool)>(initial)
        + vec_bytes::<(usize, usize, bool)>(rows);
    let budget = MemoryBudget::with_cap(Some(peak as u64 - 1));
    assert!(matches!(source.group_records_in_budget(&budget), Err(VolasError::Memory(_))));
    let budget = MemoryBudget::with_cap(Some(peak as u64));
    let records = source.group_records_in_budget(&budget).unwrap();
    assert!(records.into_iter().eq((0..rows).map(|row| (row, 1, false))));
}

#[test]
fn homogeneous_float_arithmetic_allocates_only_its_output() {
    for dtype in [DType::F64, DType::F32] {
        let a = Column::f64(vec![1.; 30_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
        let b = Column::f64(vec![2.; 30_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
        for op in [Some(BinOp::Add), Some(BinOp::Sub), Some(BinOp::Mul), None] {
            let (out, calls, bytes) = measure(|| match op {
                Some(op) => a.binary(&b, op).unwrap(),
                None => a.div(&b).unwrap(),
            });
            assert_eq!(out.len(), a.len());
            assert!(calls <= 2, "{dtype} {op:?}: {calls} allocations, {bytes} bytes");
        }
    }
}

#[test]
fn same_float_select_allocates_only_its_output() {
    for dtype in [DType::F64, DType::F32] {
        let a = Column::f64(vec![1.; 30_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
        let b = Column::f64(vec![2.; 30_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
        let cond = Column::bool(vec![true; a.len()]);
        let (out, calls, _) = measure(|| Selection::new(&a, Keep::Condition { values: &cond, keep_on_true: true }, Replacement::Aligned(&b))
            .unwrap().execute(&mut volas_core::MemoryBudget::host_default()).unwrap());
        assert!(out.equals(&a));
        assert!(calls <= 2, "{dtype}: {calls} allocations");
    }
}

#[test]
fn float_comparison_allocates_only_its_output() {
    for dtype in [DType::F64, DType::F32] {
        let a = Column::f64(vec![1.; 30_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
        let b = Column::f64(vec![2.; 30_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
        let (out, calls, _) = measure(|| a.compare(&b, CmpOp::Lt).unwrap());
        assert!(out.as_bool().unwrap().iter().all(|&x| x));
        assert!(calls <= 2, "{dtype}: {calls} allocations");
        let (orders, calls, _) = measure(|| a.order_rows(&b).unwrap());
        assert_eq!(orders.len(), a.len());
        assert_eq!(calls, 1, "{dtype}: nullable orders allocate only the output");
    }
}

#[test]
fn float_cast_preallocates_the_output_without_a_validity_mask() {
    for (from, to) in [(DType::F64, DType::F32), (DType::F32, DType::F64)] {
        let a = Column::f64(vec![1.; 30_000]).astype(volas_core::CastTarget::DType(from)).unwrap();
        let (out, calls, _) = measure(|| a.astype(volas_core::CastTarget::DType(to)).unwrap());
        assert_eq!(out.dtype(), to);
        assert_eq!(out.len(), a.len());
        assert!(calls <= 2, "{from} -> {to}: {calls} allocations");
    }
}

#[test]
fn dense_fills_reuse_storage_and_leave_nan_fact_to_the_explicit_query() {
    for dtype in [DType::F64, DType::F32] {
        for forward in [None, Some(true), Some(false)] {
            let c = Column::f64(vec![1.; 30_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
            assert_eq!(c.known_has_nan(), None);
            let fill = Column::f64(vec![2.0]);
            let mut budget = volas_core::MemoryBudget::host_default();
            let (out, calls, _) = measure(|| match forward {
                None => {
                    use volas_core::column::selection::{Keep, Replacement, Selection};
                    Selection::new(&c, Keep::ValidOrBeyondLimit { limit: None }, Replacement::Cell(&fill))
                        .unwrap()
                        .execute(&mut budget)
                        .unwrap()
                },
                Some(dir) => c.fill_dir(dir).unwrap(),
            });
            assert_eq!(c.known_has_nan(), None);
            assert!(!c.has_nan());
            assert_eq!(c.known_has_nan(), Some(false));
            assert!(out.equals(&c));
            assert_eq!(calls, 0);
        }
    }
}

#[test]
fn ordinary_string_gather_keeps_first_append_capacity() {
    let n = 30_000;
    let source = Column::str(vec!["bar".into(); n]);
    let idx: Vec<_> = (0..n).collect();
    let groups: Vec<Vec<_>> = (0..n).map(|i| vec![i]).collect();
    let bar = source.slice(0, 1).unwrap();
    for mut out in [source.take(&idx).unwrap(), volas_core::RowGroups::new(&groups, source.len()).unwrap().reduce(&source, volas_core::CombineOp::Replace).unwrap()] {
        let (_, calls, bytes) = measure(|| out.append(&bar).unwrap());
        assert_eq!(out.len(), n + 1);
        assert_eq!(calls, 0, "{calls} allocations / {bytes} bytes");
    }
}
