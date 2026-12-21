use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame, Scalar, Validity};
use volas_directive::{bind_live_frame, execute, parse, LiveFrame};

#[test]
fn missing_history_carries_a_bounded_seed_through_completion() {
    for d in ["ema:20", "crsi:3,2,5", "rsi:14", "apo:5,10,1", "ema:5@(ema:3)"] {
        let data: Vec<_> = (0..240).map(|i| 3.0 + (i as f64).sin()).collect();
        let valid = Validity::from_valid_iter(
            data.len(),
            (0..data.len()).map(|i| i >= 160 && i % 7 != 0),
        )
        .unwrap();
        let df = DataFrame::new(
            vec!["close".into()],
            vec![Column::f64_with(data, valid).unwrap()],
            None,
        )
        .unwrap();
        let node = parse(d).unwrap();
        let full = execute(&df, &node, Default::default()).unwrap();
        let mut budget = MemoryBudget::tracked();
        let mut live = LiveFrame::new(df.slice_rows_funded(0, 100, volas_core::SliceMode::ReadOnly, &budget).unwrap()).unwrap();
        let bound = bind_live_frame(&live, &node).unwrap();
        live.install_computed(d, bound, Default::default(), &mut budget).unwrap();
        for row in 100..full.len() {
            live = live.slice_rows(live.height() - 2, live.height(), &mut budget).unwrap();
            live.append_rows(&df.slice_rows_funded(row, row + 1, volas_core::SliceMode::ReadOnly, &budget).unwrap(), &mut budget).unwrap();
            let outcome = live.refresh_cached(Some(d), &mut budget).unwrap();
            assert!(outcome.changed, "{d}: row {row}");
            let out = live.frame().column(d).unwrap();
            let last = out.len() - 1;
            assert_eq!(out.is_valid(last), full.is_valid(row), "{d}, {row}");
            match (
                out.numeric_scalar_at(last).unwrap(),
                full.numeric_scalar_at(row).unwrap(),
            ) {
                (Scalar::F64(got), Scalar::F64(want)) => {
                    assert_eq!(got.to_bits(), want.to_bits(), "{d}, {row}")
                }
                (got, want) => assert_eq!(got, want, "{d}, {row}"),
            }
        }
    }
}
