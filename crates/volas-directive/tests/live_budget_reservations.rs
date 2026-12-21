//! Boundary tests for memory budget admission, rollback, and drop release on `LiveFrame`.

use volas_compute::IndicatorOptions;
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame, VolasError};
use volas_directive::{bind_live_frame, parse, LiveFrame, ServiceError};

fn frame(n: usize) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64((0..n).map(|i| 1.0 + i as f64).collect())],
        None,
    )
    .unwrap()
}

#[test]
fn live_frame_releases_all_debits_on_drop_and_rolls_back_on_cap_refusal() {
    let mut budget = MemoryBudget::with_cap(2 << 20);
    {
        let mut live = LiveFrame::new_in_budget(frame(128), &mut budget).unwrap();
        let ast = bind_live_frame(&live, &parse("ema:5").unwrap()).unwrap();
        live.install_computed("ema:5", ast, IndicatorOptions::default(), &mut budget)
            .unwrap();
        assert!(budget.report().reserved_bytes > 0);

        let mut tiny = MemoryBudget::with_cap_and_quantum(1, 1);
        let err = live.try_clone(&mut tiny).err().expect("try_clone should fail");
        assert!(matches!(err, VolasError::Memory(_)));
        assert_eq!(tiny.report().reserved_bytes, 0);
        assert!(tiny.report().refusal_count >= 1);

        let err = live.encode_continuation(&mut tiny).err().expect("encode_continuation should fail");
        assert!(matches!(err, ServiceError::Core(VolasError::Memory(_))));
        assert_eq!(tiny.report().reserved_bytes, 0);
        assert!(tiny.report().refusal_count >= 2);
    }
    assert_eq!(budget.report().reserved_bytes, 0);
}
