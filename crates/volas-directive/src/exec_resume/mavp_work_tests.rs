//! Work bound for serving refresh of an already selected recursive MAVP lane.

use volas_core::{Column, DataFrame, MemoryBudget};
use volas_numeric::exact::work::measure_work;

#[test]
fn mavp_tail_refresh_keeps_linear_recovery_work() {
    const W: usize = 18;
    const FROM: usize = 6 * W;
    const N: usize = FROM + 24;
    let rows = |start, end| DataFrame::new(
        vec!["close".into(), "p".into()],
        vec![Column::f64((start..end).map(|row| (row + 1) as f64).collect()), Column::f64(vec![W as f64; end - start])],
        None,
    ).unwrap();
    let name = "mavp:18,18,8@close,p";
    let mut budget = MemoryBudget::host_default();
    let mut live = crate::LiveFrame::new(rows(0, FROM)).unwrap();
    let node = crate::bind_live_frame(&live, &crate::parse(name).unwrap()).unwrap();
    live.install_computed(name, node.clone(), Default::default(), &mut budget).unwrap();
    live.append_rows(&rows(FROM, N), &mut budget).unwrap();

    let ((), _) = measure_work(4 * N, || live.refresh_cached(Some(name), &mut budget).unwrap());

    let values = live.frame().column(name).unwrap();
    for row in FROM..N {
        assert!(values.is_valid(row));
        // A seeded EMA on a unit ramp has lag (W - 1) / 2 at each
        // cascade stage. T3 applies three factors of (1 + v) - v·EMA.
        let factor = 0.7_f64;
        let lag = (W - 1) as f64 / 2.0;
        let x = (row + 1) as f64;
        let expected = (1.0 + factor).powi(3) * (x - 3.0 * lag)
            - 3.0 * factor * (1.0 + factor).powi(2) * (x - 4.0 * lag)
            + 3.0 * factor.powi(2) * (1.0 + factor) * (x - 5.0 * lag)
            - factor.powi(3) * (x - 6.0 * lag);
        assert!((values.get_f64(row) - expected).abs() < 1e-10);
    }
    let batch = crate::exec::execute(&rows(0, N), &node, Default::default()).unwrap();
    assert!(values.equals(&batch));
    let (_, state, _, _) = crate::exec::execute_with_states_and_anchors_in(
        &rows(0, N), &node, Default::default(), &mut budget,
    ).unwrap();
    let saved = budget.transient(|scope| live.continuation(scope)).unwrap();
    let after = saved.computed[0].state.as_ref().unwrap();
    assert_eq!(after.binding.covered.end, N);
    assert!(after.words.iter().map(|x| x.to_bits()).eq(state.unwrap().iter().map(|x| x.to_bits())));
}
