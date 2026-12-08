use volas_core::{Column, DataFrame, MemoryBudget, Scalar, Validity};
use volas_directive::{parse, exec::{capture, execute, execute_resume}};

#[test]
fn missing_history_carries_a_bounded_seed_through_completion() {
    for d in ["ema:20", "crsi:3,2,5", "rsi:14", "apo:5,10,1", "ema:5@(ema:3)"] {
        let data: Vec<_> = (0..240).map(|i| 3.0 + (i as f64).sin()).collect();
        let valid = Validity::from_valid_iter(data.len(), (0..data.len()).map(|i| i >= 160 && i % 7 != 0)).unwrap();
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64_with(data, valid).unwrap()], None).unwrap();
        let node = parse(d).unwrap();
        let full = execute(&df, &node, Default::default()).unwrap();
        let mut state = capture(&df, &node, 100, Default::default()).unwrap().unwrap_or_else(|| panic!("unseeded {d}"));
        let longer = capture(&df, &node, 150, Default::default()).unwrap().unwrap();
        assert_eq!(state.state.as_ref().unwrap().len(), longer.state.as_ref().unwrap().len(), "{d}");
        for row in 100..full.len() {
            // The caller has discarded all but its latest raw rows.
            let window = df.slice_data(row - 2, row + 1).unwrap();
            let (out, after) = execute_resume(
                &window, &node, &state, 2..3, 0, Default::default(), &mut MemoryBudget::host_default(),
            ).unwrap().unwrap_or_else(|| panic!("{d}: row {row}: {state:?}"));
            assert_eq!(after.at, row);
            assert_eq!(out.is_valid(0), full.is_valid(row), "{d}, {row}");
            match (out.numeric_scalar_at(0).unwrap(), full.numeric_scalar_at(row).unwrap()) {
                (Scalar::F64(got), Scalar::F64(want)) => assert_eq!(got.to_bits(), want.to_bits(), "{d}, {row}"),
                (got, want) => assert_eq!(got, want, "{d}, {row}"),
            }
            state = after;
        }
    }
}
