#[path = "support/session.rs"]
mod session;

use volas_core::{Column, DataFrame, Scalar, Validity};
use volas_directive::{
    exec::{execute},
    PreparedCache,
    live::LiveFrame,
    parse,
};
use session::capture;

#[test]
fn missing_history_carries_a_bounded_seed_through_completion() {
    for d in ["ema:20", "crsi:3,2,5", "rsi:14", "apo:5,10,1", "ema:5@(ema:3)"] {
        let data: Vec<_> = (0..240).map(|i| 3.0 + (i as f64).sin()).collect();
        let valid = Validity::from_valid_iter(data.len(), (0..data.len()).map(|i| i >= 160 && i % 7 != 0)).unwrap();
        let df = DataFrame::new(vec!["close".into()], vec![Column::f64_with(data, valid).unwrap()], None).unwrap();
        let node = parse(d).unwrap();
        let full = execute(&df, &node, Default::default()).unwrap();
        let state = capture(&df, &node, 100, Default::default()).unwrap().unwrap_or_else(|| panic!("unseeded {d}"));
        let longer = capture(&df, &node, 150, Default::default()).unwrap().unwrap();
        assert_eq!(state.state.as_ref().unwrap().len(), longer.state.as_ref().unwrap().len(), "{d}");
        let mut live = LiveFrame::new(df.slice_data(0, 100).unwrap()).unwrap();
        PreparedCache::prepare_in(&live, &node, d, 0, Default::default(), &mut volas_core::MemoryBudget::host_default()).unwrap().publish_in(&mut live, &mut volas_core::MemoryBudget::host_default()).unwrap();
        for row in 100..full.len() {
            // The caller has discarded all but its latest raw rows.
            live = live.slice_rows(live.height() - 2, live.height(), &mut volas_core::MemoryBudget::host_default()).unwrap();
            live.append_rows(&df.slice_data(row, row + 1).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
            let (published, res) =
                live.refresh_cached_reporting(Some(d), &mut volas_core::MemoryBudget::host_default());
            res.unwrap();
            assert!(published, "{d}: row {row}");
            let out = live.frame().column(d).unwrap();
            let last = out.len() - 1;
            assert_eq!(out.is_valid(last), full.is_valid(row), "{d}, {row}");
            match (out.numeric_scalar_at(last).unwrap(), full.numeric_scalar_at(row).unwrap()) {
                (Scalar::F64(got), Scalar::F64(want)) => assert_eq!(got.to_bits(), want.to_bits(), "{d}, {row}"),
                (got, want) => assert_eq!(got, want, "{d}, {row}"),
            }
        }
    }
}
