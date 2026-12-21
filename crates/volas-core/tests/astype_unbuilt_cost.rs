//! A cast priced before its column is built — from the column's rows and its dtype when
//! known — never needs less than the same cast of the column once built.
use volas_core::column::CastPlan;
use volas_core::materialization::{AllocLayout, BufferLayout, Utf8BufferLayout, ValidityLayout};
use volas_core::{BudgetLedgerHandle, CastTarget, Column, ColumnView, DType, Element, MemoryBudget};

fn buffer_bytes<T: Element>(n: usize) -> u128 { BufferLayout::<T>::new(n).exact_bytes().unwrap() }
fn utf8_buffer_bytes(rows: usize, payload: usize) -> u128 { Utf8BufferLayout::new(rows, payload).exact_bytes().unwrap() }
fn validity_bytes(n: usize) -> u128 { ValidityLayout::new(n).exact_bytes().unwrap() }

/// Columns of every dtype holding their widest cells, with and without a missing one.
fn built() -> Vec<Column> {
    vec![
        Column::f64(vec![-5e-324, f64::NAN, 1.5]),
        Column::f64(vec![-5e-324, 2.0, 1.5]),
        Column::f32(vec![-1e-45, f32::NAN]),
        Column::i64_from_options([Some(i64::MIN), None]),
        Column::i64(vec![i64::MIN, 7]),
        Column::i32(vec![i32::MIN, 3]),
        Column::bool_from_options([Some(false), None]),
        Column::bool(vec![false, true]),
        { let values = vec![i64::MAX, volas_core::datetime::NAT]; let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() },
        Column::str_from_options_in_budget([Some("text".to_owned()), None], &mut MemoryBudget::tracked()).unwrap(),
        Column::str(vec!["12".to_owned(), "x".to_owned()]),
    ]
}

#[test]
fn a_cast_priced_before_its_column_is_built_needs_no_less_than_once_it_is() {
    for col in built() {
        for target in DType::ALL {
            let budget_h = BudgetLedgerHandle::tracked();
            let mut budget = budget_h.open_budget();
            let cast_target = CastTarget::DType(target);
            let at = format!("{} -> {target}", col.dtype());
            if cast_target.check(col.dtype()).is_ok() {
                let res = col.astype_in_budget(cast_target, &mut budget);
                match res {
                    Ok(out) => {
                        let report = budget_h.report();
                        if col.dtype() == target || (col.dtype() == DType::Datetime && target == DType::I64) {
                            let admitted_h = BudgetLedgerHandle::tracked();
                            let mut admitted = admitted_h.open_budget();
                            let mut scope = admitted.scope();
                            col.admit_storage_in(&mut scope).unwrap();
                            scope.commit();
                            admitted_h.reset_peak();
                            let before = admitted_h.report().committed_bytes;
                            let reused = col.astype_in_budget(cast_target, &mut admitted).unwrap();
                            assert_eq!(admitted_h.report().committed_bytes, before, "{at}");
                            assert_eq!(admitted_h.report().peak_committed_bytes, before, "{at}");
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
                            let new_validity = col.dtype() == DType::Utf8 && target.is_numeric() && out.has_missing();
                            let peak = CastPlan::for_column_target(&col, cast_target).unwrap().peak_bytes() as u64;
                            assert_eq!(
                                u128::from(peak),
                                out_bytes + if new_validity { validity_bytes(n) } else { 0 },
                                "{at}"
                            );
                            assert_eq!(report.peak_committed_bytes, u128::from(peak), "{at}");
                            let mut exact = MemoryBudget::with_cap(peak);
                            let admitted = col.astype_in_budget(cast_target, &mut exact).unwrap();
                            assert_eq!(admitted.storage_bytes(), out.storage_bytes(), "{at}");
                            let short_h = BudgetLedgerHandle::with_cap(peak - 1);
                            let mut short = short_h.open_budget();
                            assert!(
                                matches!(
                                    col.astype_in_budget(cast_target, &mut short),
                                    Err(volas_core::VolasError::Memory(_))
                                ),
                                "{at}"
                            );
                            assert_eq!(short_h.report().committed_bytes, 0, "{at}");
                            drop(out);
                            assert_eq!(budget_h.report().committed_bytes, 0, "{at}");
                        }
                    }
                    Err(
                        volas_core::VolasError::InvalidCastValue(_)
                        | volas_core::VolasError::PrecisionLoss(_)
                        | volas_core::VolasError::Overflow(_)
                        | volas_core::VolasError::Value(_),
                    ) => {
                        assert_eq!(budget_h.report().committed_bytes, 0, "{at}");
                    }
                    Err(other) => panic!("{at}: unexpected error {other:?}"),
                }
            }
        }
    }
}
