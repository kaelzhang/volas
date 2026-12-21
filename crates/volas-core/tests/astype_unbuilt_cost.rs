//! A cast priced before its column is built — from the column's rows and its dtype when
//! known — never needs less than the same cast of the column once built.
use volas_core::{CastTarget, Column, ColumnView, DType, Element, MemoryBudget};

fn buffer_bytes<T: Element>(n: usize) -> u64 {
    (n * std::mem::size_of::<T>()) as u64
}
fn utf8_buffer_bytes(rows: usize, payload: usize) -> u64 {
    ((rows + 1) * std::mem::size_of::<i64>() + payload) as u64
}
fn validity_bytes(n: usize) -> u64 {
    (n.div_ceil(64) * std::mem::size_of::<u64>()) as u64
}

/// Columns of every dtype holding their widest cells, with and without a missing one.
fn built() -> Vec<Column> {
    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut res = budget.try_reserve(0, "str").unwrap();
    let str_opt = Column::str_from_options_funded([Some("text"), None].into_iter(), &mut res).unwrap();
    drop(res);
    vec![
        Column::f64(vec![-5e-324, f64::NAN, 1.5]),
        Column::f64(vec![-5e-324, 2.0, 1.5]),
        Column::f32(vec![-1e-45, f32::NAN]),
        Column::i64_from_options([Some(i64::MIN), None]),
        Column::i64(vec![i64::MIN, 7]),
        Column::i32(vec![i32::MIN, 3]),
        Column::bool_from_options([Some(false), None]),
        Column::bool(vec![false, true]),
        {
            let values = vec![i64::MAX, volas_core::datetime::NAT];
            let valid = volas_core::Validity::from_valid_iter(
                values.len(),
                values.iter().map(|&value| value != i64::MIN),
            )
            .unwrap();
            Column::datetime_with(values, valid).unwrap()
        },
        str_opt,
        Column::str(vec!["12".to_owned(), "x".to_owned()]),
    ]
}

#[test]
fn a_cast_priced_before_its_column_is_built_needs_no_less_than_once_it_is() {
    for col in built() {
        for target in DType::ALL {
            let budget = MemoryBudget::tracked_with_quantum(1);
            let cast_target = CastTarget::DType(target);
            let at = format!("{} -> {target}", col.dtype());
            if cast_target.check(col.dtype()).is_ok() {
                let res = col.astype_funded(cast_target, &budget);
                match res {
                    Ok(out) => {
                        let report = budget.report();
                        if col.dtype() == target || (col.dtype() == DType::Datetime && target == DType::I64) {
                            let admitted = MemoryBudget::tracked_with_quantum(1);
                            let mut pre = col.clone();
                            pre.admit_on(&admitted, "pre-admit").unwrap();
                            admitted.reset_peak();
                            let before = admitted.report().reserved_bytes;
                            let reused = pre.astype_funded(cast_target, &admitted).unwrap();
                            assert_eq!(admitted.report().reserved_bytes, before, "{at}");
                            assert_eq!(admitted.report().peak_reserved_bytes, before, "{at}");
                            if col.dtype() == target {
                                assert_eq!(reused.storage_identity(), col.storage_identity(), "{at}");
                            }
                        } else {
                            let n = out.len();
                            let out_bytes = match out.view() {
                                ColumnView::F64(_, _) => buffer_bytes::<f64>(n),
                                ColumnView::F32(_, _) => buffer_bytes::<f32>(n),
                                ColumnView::I64(_, _) | ColumnView::Datetime(_, _) => buffer_bytes::<i64>(n),
                                ColumnView::I32(_, _) => buffer_bytes::<i32>(n),
                                ColumnView::Bool(_, _) => buffer_bytes::<bool>(n),
                                ColumnView::Str(buf, _) => utf8_buffer_bytes(n, buf.buffers().1.len()),
                            };
                            let has_validity_bytes = out.has_missing();
                            let expected = out_bytes + if has_validity_bytes { validity_bytes(n) } else { 0 };
                            let peak = report.peak_reserved_bytes;
                            assert_eq!(peak, expected, "{at}");
                            let exact = MemoryBudget::with_cap_and_quantum(peak, 1);
                            let admitted = col.astype_funded(cast_target, &exact).unwrap();
                            assert_eq!(admitted.storage_bytes(), out.storage_bytes(), "{at}");
                            drop(admitted);
                            assert_eq!(exact.report().reserved_bytes, 0, "{at}");
                            let short = MemoryBudget::with_cap_and_quantum(peak - 1, 1);
                            assert!(
                                matches!(
                                    col.astype_funded(cast_target, &short),
                                    Err(volas_core::VolasError::Memory(_))
                                ),
                                "{at}"
                            );
                            assert_eq!(short.report().reserved_bytes, 0, "{at}");
                            drop(out);
                            assert_eq!(budget.report().reserved_bytes, 0, "{at}");
                        }
                    }
                    Err(
                        volas_core::VolasError::InvalidCastValue(_)
                        | volas_core::VolasError::PrecisionLoss(_)
                        | volas_core::VolasError::Overflow(_)
                        | volas_core::VolasError::Value(_),
                    ) => {
                        assert_eq!(budget.report().reserved_bytes, 0, "{at}");
                    }
                    Err(other) => panic!("{at}: unexpected error {other:?}"),
                }
            }
        }
    }
}
