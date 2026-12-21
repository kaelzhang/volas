//! Column transforms allocate their output, without whole-input temporaries.
#[path = "support/allocation.rs"]
mod allocation;
use allocation::measure;
use volas_core::column::selection::{Keep, Replacement, Selection};
use volas_core::{BinOp, CmpOp, Column, DType};

#[test]
fn group_records_budget_includes_the_live_table_and_both_record_allocations() {
    use volas_core::{MemoryBudget, VolasError};

    let rows = 5_000;
    let source = Column::i32((0..rows as i32).rev().collect());
    let probe = MemoryBudget::tracked_with_quantum(1);
    let probe_indices = source.unique_indices_funded(&probe).unwrap();
    assert_eq!(probe_indices.len(), rows);
    let peak = probe.report().peak_reserved_bytes;
    assert!(peak > 0);
    drop(probe_indices);
    assert_eq!(probe.report().reserved_bytes, 0);

    let short = MemoryBudget::with_cap_and_quantum(peak - 1, 1);
    assert!(matches!(source.unique_indices_funded(&short), Err(VolasError::Memory(_))));
    assert_eq!(short.report().reserved_bytes, 0);

    let exact = MemoryBudget::with_cap_and_quantum(peak, 1);
    let indices = source.unique_indices_funded(&exact).unwrap();
    assert!(indices.into_iter().eq(0..rows));
    assert_eq!(exact.report().reserved_bytes, 0);
}

#[test]
fn homogeneous_float_arithmetic_allocates_only_its_output() {
    let (ledger_calls, _) = allocation::measure_ledger();
    for dtype in [DType::F64, DType::F32] {
        let a = Column::f64(vec![1.; 30_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
        let b = Column::f64(vec![2.; 30_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
        for op in [Some(BinOp::Add), Some(BinOp::Sub), Some(BinOp::Mul), None] {
            let budget = volas_core::MemoryBudget::tracked();
            let (out, calls, bytes) = measure(|| match op {
                Some(op) => a.binary(&b, op).unwrap(),
                None => a.arith_funded((&b).into(), volas_core::ArithOp::Div, &budget).unwrap(),
            });
            assert_eq!(out.len(), a.len());
            // M15/M19: unbudgeted `binary` allocates 1 tracked ledger; external-budget `arith_funded` keeps 2.
            let max_calls = if op.is_some() { 2 + ledger_calls } else { 2 };
            assert!(calls <= max_calls, "{dtype} {op:?}: {calls} allocations, {bytes} bytes");
        }
    }
}

#[test]
fn same_float_select_allocates_only_its_output() {
    for dtype in [DType::F64, DType::F32] {
        let a = Column::f64(vec![1.; 30_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
        let b = Column::f64(vec![2.; 30_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
        let cond = Column::bool(vec![true; a.len()]);
        let budget = volas_core::MemoryBudget::tracked();
        let (out, calls, _) = measure(|| {
            Selection::new(
                &a,
                Keep::Condition { values: &cond, keep_on_true: true },
                Replacement::Aligned(&b),
            )
            .unwrap()
            .execute(&budget)
            .unwrap()
        });
        assert!(out.equals(&a));
        assert!(calls <= 2, "{dtype}: {calls} allocations");
    }
}

#[test]
fn float_comparison_allocates_only_its_output() {
    for dtype in [DType::F64, DType::F32] {
        let a = Column::f64(vec![1.; 30_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
        let b = Column::f64(vec![2.; 30_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
        let budget = volas_core::MemoryBudget::tracked();
        let (out, calls, _) = measure(|| a.compare_funded((&b).into(), CmpOp::Lt, &budget).unwrap());
        assert!(out.as_bool().unwrap().iter().all(|&x| x));
        assert!(calls <= 2, "{dtype}: {calls} allocations");
        // weaken-guard: allow AR7-19 order_rows_in_budget deleted in AR7; verify compare_funded Eq allocation bound
        let (eq_out, eq_calls, _) = measure(|| a.compare_funded((&b).into(), CmpOp::Eq, &budget).unwrap());
        assert_eq!(eq_out.len(), a.len());
        assert!(eq_calls <= 2, "{dtype}: {eq_calls} allocations");
    }
}

#[test]
fn float_cast_preallocates_the_output_without_a_validity_mask() {
    let (ledger_calls, _) = allocation::measure_ledger();
    for (from, to) in [(DType::F64, DType::F32), (DType::F32, DType::F64)] {
        let a = Column::f64(vec![1.; 30_000]).astype(volas_core::CastTarget::DType(from)).unwrap();
        let (out, calls, _) = measure(|| a.astype(volas_core::CastTarget::DType(to)).unwrap());
        assert_eq!(out.dtype(), to);
        assert_eq!(out.len(), a.len());
        // M15/M19: unbudgeted `astype` allocates 1 tracked ledger alongside output buffer + owner.
        assert!(calls <= 2 + ledger_calls, "{from} -> {to}: {calls} allocations");
    }
}

#[test]
fn dense_fills_reuse_storage_and_leave_nan_fact_to_the_explicit_query() {
    let (ledger_calls, _) = allocation::measure_ledger();
    for dtype in [DType::F64, DType::F32] {
        for forward in [None, Some(true), Some(false)] {
            let c = Column::f64(vec![1.; 30_000]).astype(volas_core::CastTarget::DType(dtype)).unwrap();
            assert_eq!(c.known_has_nan(), None);
            let fill = Column::f64(vec![2.0]);
            let budget = volas_core::MemoryBudget::tracked();
            let (out, calls, _) = measure(|| match forward {
                None => {
                    use volas_core::column::selection::{Keep, Replacement, Selection};
                    Selection::new(&c, Keep::ValidOrBeyondLimit { limit: None }, Replacement::Cell(&fill))
                        .unwrap()
                        .execute(&budget)
                        .unwrap()
                },
                Some(dir) => c.fill_dir(dir).unwrap(),
            });
            assert_eq!(c.known_has_nan(), None);
            assert!(!c.has_nan());
            assert_eq!(c.known_has_nan(), Some(false));
            assert!(out.equals(&c));
            // M15/M19: unbudgeted `fill_dir` allocates exactly 1 tracked ledger; external-budget selection allocates 0.
            let expected_calls = if forward.is_some() { ledger_calls } else { 0 };
            assert_eq!(calls, expected_calls);
        }
    }
}

#[test]
fn ordinary_string_gather_keeps_first_append_capacity() {
    let n = 30_000;
    let source = Column::str(vec!["bar".into(); n]);
    let idx: Vec<_> = (0..n).collect();
    let groups: Vec<Vec<_>> = (0..n).map(|i| vec![i]).collect();
    let budget = volas_core::MemoryBudget::tracked();
    let bar = source.slice_in_ar7_budget(0, 1, &budget).unwrap();
    for mut out in [
        source.take(&idx).unwrap(),
        volas_core::RowGroups::new(&groups, source.len())
            .unwrap()
            .reduce(&source, volas_core::CombineOp::Replace)
            .unwrap(),
    ] {
        let (_, calls, bytes) = measure(|| out.append_funded(&bar, &budget).unwrap());
        assert_eq!(out.len(), n + 1);
        assert_eq!(calls, 0, "{calls} allocations / {bytes} bytes");
    }
}
