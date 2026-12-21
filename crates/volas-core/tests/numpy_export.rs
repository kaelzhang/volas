//! Float64 export preserves exact conversion, validity, and float bits.
#[path = "support/allocation.rs"]
mod allocation;
use allocation::measure;
use volas_core::{Column, DataFrame, Validity, VolasError};

#[test]
fn each_column_export_allocates_only_its_destination() {
    let df = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![
            Column::f64(vec![1.; 30_000]),
            Column::f64(vec![-0.; 30_000]),
        ],
        None,
    )
    .unwrap();
    assert_eq!((df.height(), df.width()), (30_000, 2));
    let (ledger_calls, ledger_bytes) = allocation::measure_ledger();
    for (column, value) in df.columns().iter().zip([1.0f64, -0.0]) {
        let (out, calls, bytes) = measure(|| column.to_f64_vec().unwrap());
        assert_eq!(out.len(), 30_000);
        assert!(out.iter().all(|number| number.to_bits() == value.to_bits()));
        // M15/M19: unbudgeted `to_f64_vec` allocates 1 destination vector + 1 tracked ledger.
        assert_eq!((calls, bytes), (1 + ledger_calls, 30_000 * 8 + ledger_bytes));
    }
}

#[test]
fn float64_export_accepts_exact_wide_integers() {
    for value in [1_i64 << 60, i64::MIN] {
        let column = Column::i64_from_options([Some(value), None]);
        assert!(column.check_f64_export(0..2, Some("trade_id")).is_ok());
        let vec = column.to_f64_vec().unwrap();
        assert_eq!(vec[0], value as f64);
        assert!(vec[1].is_nan());
        let df = DataFrame::new(vec!["trade_id".into()], vec![column], None).unwrap();
        let values = df.columns()[0].to_f64_vec().unwrap();
        assert_eq!(values[0], value as f64);
        assert!(values[1].is_nan());
    }
}

#[test]
fn float64_export_rejects_out_of_domain_int64() {
    for value in [(1 << 53) + 1, (1 << 60) + 1] {
        for column in [
            Column::i64(vec![value, 3]),
            Column::i64_from_options([Some(value), None]),
        ] {
            assert!(matches!(column.to_f64_vec(), Err(VolasError::PrecisionLoss(_))));
            assert!(matches!(
                column.check_f64_export(0..2, Some("trade_id")),
                Err(VolasError::PrecisionLoss(ref message))
                    if message == &format!("column \"trade_id\": {value} is not exactly representable as float64")
            ));
            assert!(matches!(
                column.check_f64_export(0..2, None),
                Err(VolasError::PrecisionLoss(ref message))
                    if message == &format!("{value} is not exactly representable as float64")
            ));
            let df = DataFrame::new(vec!["trade_id".into()], vec![column], None).unwrap();
            assert!(matches!(df.columns()[0].check_f64_export(0..df.height(), Some(&df.names()[0])), Err(VolasError::PrecisionLoss(message))
                if message == format!("column \"trade_id\": {value} is not exactly representable as float64")));
        }
    }
}

#[test]
fn float64_export_ignores_out_of_range_missing_payload() {
    let validity = Validity::from_valid_iter(2, [false, true]).unwrap();
    let column = Column::from_i64_buffer(vec![i64::MAX, 1 << 53].into(), validity).unwrap();
    let df = DataFrame::new(vec!["trade_id".into()], vec![column], None).unwrap();
    let values = df.columns()[0].to_f64_vec().unwrap();
    assert!(values[0].is_nan());
    assert_eq!(values[1], (1_u64 << 53) as f64);
}

#[test]
fn checked_float_exports_reject_out_of_domain_datetime_nanoseconds() {
    let epoch = (1 << 53) + 1;
    let column = Column::datetime(vec![epoch]).unwrap();
    assert!(matches!(column.to_f64_vec(), Err(VolasError::PrecisionLoss(_))));
    let df = DataFrame::new(vec!["when".into()], vec![column], None).unwrap();
    assert!(matches!(df.columns()[0].check_f64_export(0..df.height(), Some(&df.names()[0])), Err(VolasError::PrecisionLoss(message))
        if message.contains("when") && message.contains(&epoch.to_string())));
}

#[test]
fn float64_column_exports_keep_missing_and_float_bits() {
    let cols = vec![
        Column::f64(vec![-0., f64::from_bits(0xfff8_0000_0000_0024), 1.]),
        Column::f32(vec![-0., f32::NAN, f32::from_bits(1)]),
        Column::i64_from_options([Some(1 << 53), None, Some(-2)]),
        Column::bool_from_options([None, Some(false), Some(true)]),
        { let values = vec![1, i64::MIN, 3]; let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() },
        {
            let budget = volas_core::MemoryBudget::tracked_with_quantum(1);
            let mut res = budget.try_reserve(0, "str").unwrap();
            Column::str_from_options_funded([Some("text"), None, Some("")].into_iter(), &mut res)
                .unwrap()
        },
    ];
    let names = (0..cols.len()).map(|i| format!("c{i}")).collect();
    let df = DataFrame::new(names, cols.clone(), None).unwrap();
    assert_eq!((df.height(), df.width()), (3, 6));
    let nan = f64::NAN.to_bits();
    let expected = [
        [(-0.0f64).to_bits(), 0xfff8_0000_0000_0024, 1.0f64.to_bits()],
        [(-0.0f64).to_bits(), nan, (2.0f64.powi(-149)).to_bits()],
        [(2.0f64.powi(53)).to_bits(), nan, (-2.0f64).to_bits()],
        [nan, 0.0f64.to_bits(), 1.0f64.to_bits()],
        [1.0f64.to_bits(), nan, 3.0f64.to_bits()],
        [nan; 3],
    ];
    for (column, expected) in df.columns().iter().zip(expected) {
        let out = column.to_f64_vec().unwrap();
        assert_eq!(out.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), expected);
    }
    let mut out = df.columns()[0].to_f64_vec().unwrap();
    out[0] = 24.;
    assert_eq!(df.columns()[0].get_f64(0).to_bits(), (-0f64).to_bits());
}
