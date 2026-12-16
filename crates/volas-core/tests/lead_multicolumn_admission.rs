//! Host-memory admission tests for column concatenation and row admission.

use volas_core::{host_memory, Column, DataFrame, Validity, VolasError};

#[test]
fn column_concat_and_admit_data_rows_admit_cumulative_bytes() {
    let nrows = 5_000_000;
    let ncols = (host_memory() as usize) / (nrows * 8) + 2;
    let shared_f64 = Column::f64(vec![1.0; nrows]);
    let refs: Vec<&Column> = vec![&shared_f64; ncols];
    assert!(matches!(join_columns(&refs), Err(VolasError::Memory(_))));

    // String concat admission on shared string columns.
    let big = "s".repeat(4_000_000);
    let str_n = (host_memory() as usize) / big.len() + 2;
    let shared_str = Column::str_with(vec![big], Validity::from_valid_iter(1, [true]).unwrap()).unwrap();
    let str_refs: Vec<&Column> = vec![&shared_str; str_n];
    assert!(matches!(join_columns(&str_refs), Err(VolasError::Memory(_))));

    // Nullable int64 concat admission.
    let shared_i64 = Column::i64_with(vec![1; nrows], Validity::from_valid_iter(nrows, (0..nrows).map(|i| i != 0)).unwrap()).unwrap();
    let i64_refs: Vec<&Column> = vec![&shared_i64; ncols];
    assert!(matches!(join_columns(&i64_refs), Err(VolasError::Memory(_))));

    // admit_data_rows dtype conversion across shared columns refuses before allocating.
    let names: Vec<String> = (0..ncols).map(|i| format!("col_{i}")).collect();
    let empty_f64 = Column::f64(vec![]);
    let target = DataFrame::new(names.clone(), vec![empty_f64; ncols], None).unwrap();
    let shared_f32 = Column::f32(vec![1.0; nrows]);
    let incoming = DataFrame::new(names.clone(), vec![shared_f32; ncols], None).unwrap();
    assert!(matches!(target.admit_data_rows_in_budget(&incoming, &mut volas_core::MemoryBudget::host_default()), Err(VolasError::Memory(_))));

    // admit_data_rows missing-column padding across many columns refuses before allocating.
    let empty_i64 = Column::i64(vec![]);
    let wide_i64_target = DataFrame::new(names, vec![empty_i64; ncols], None).unwrap();
    let one_col = DataFrame::new(vec!["col_0".into()], vec![Column::i64(vec![1; nrows])], None).unwrap();
    assert!(matches!(wide_i64_target.admit_data_rows_in_budget(&one_col, &mut volas_core::MemoryBudget::host_default()), Err(VolasError::Memory(_))));

    // Nullable i32 -> i64 conversion via admit_data_rows preserves NA and admits validity bytes.
    let small_target = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1])], None).unwrap();
    let small_in = DataFrame::new(
        vec!["x".into()],
        vec![Column::i32_with(vec![2, 0], Validity::from_valid_iter(2, [true, false]).unwrap()).unwrap()],
        None,
    )
    .unwrap();
    let converted = small_target.admit_data_rows_in_budget(&small_in, &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(converted.column("x").unwrap().is_valid(0) && !converted.column("x").unwrap().is_valid(1));
}

fn join_columns(parts: &[&Column]) -> volas_core::Result<Column> {
    use volas_core::column::join::ColumnSegment;
    use volas_core::{DType, MaterializationPlan, MemoryBudget};

    let segments: Vec<_> = parts.iter()
        .map(|col| ColumnSegment::Slice(col, 0..col.len()))
        .collect();
    let layout = Column::plan_join_segments(&segments, DType::F64)?;
    let count = parts.iter().map(|column| column.len()).sum();
    let (plan, slot) = MaterializationPlan::single(
        "concatenated column bytes", count, layout.buffer_kind(),
    );
    let mut budget = MemoryBudget::host_default();
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope)?;
    let out = Column::join_segments_admitted(&segments, layout, &mut admitted, slot)?;
    admitted.finish();
    scope.commit();
    Ok(out)
}
