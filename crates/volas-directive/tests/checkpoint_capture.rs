use volas_core::{Column, DataFrame, MemoryBudget};
use volas_directive::exec::{
    admits_state, execute, execute_for_cache, execute_resume,
    execute_with_states_and_anchors_in, initial_state,
};
use volas_directive::parse;

fn assert_bits(actual: &[f64], expected: &[f64], expr: &str) {
    assert_eq!(actual.len(), expected.len(), "{expr}");
    for (row, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "{expr}: row {row}");
    }
}

#[test]
fn seeded_checkpoints_require_the_current_input_reach() {
    let (end, rows) = (40, 64);
    let close: Vec<_> = (0..rows).map(|i| 42.0 + (i as f64 * 0.2).sin()).collect();
    let df = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![
            Column::f64(close.iter().map(|x| x + 1.0).collect()),
            Column::f64(close.iter().map(|x| x - 1.0).collect()),
            Column::f64(close),
        ],
        None,
    ).unwrap();
    for (expr, reach, inputs) in [
        ("apo:2,6,1", 6, &["close"][..]),
        ("ppo:2,6,1", 6, &["close"][..]),
        ("macdext:2,1,6,1", 6, &["close"][..]),
        ("stoch.d:5,3,1,3,1", 9, &["high", "low", "close"][..]),
        ("stochf.d:5,3,1", 7, &["high", "low", "close"][..]),
        ("stoch_momentum:5,3", 9, &["high", "low", "close"][..]),
        ("stoch_momentum.signal:5,3,2", 10, &["high", "low", "close"][..]),
        ("adx:5", 0, &["high", "low", "close"][..]),
        ("stochrsi.k:3,6", 5, &["close"][..]),
    ] {
        let ast = parse(expr).unwrap();
        let canonical = initial_state(&df, &ast, end, Default::default()).unwrap().unwrap();
        let kernel_len = canonical[0] as usize;
        assert!(kernel_len > 0, "{expr}");
        assert_ne!(canonical[1] as usize, reach, "{expr}");
        assert_eq!(canonical[2] as usize, (1 << inputs.len()) - 1, "{expr}");
        assert!(admits_state(&ast, &canonical), "{expr}");
        let (resumed, _) = execute_resume(&df, &ast, &canonical, end, rows, 0).unwrap().unwrap();
        let stateless = execute(&df, &ast, Default::default()).unwrap();
        assert_bits(resumed.as_f64().unwrap(), &stateless.as_f64().unwrap()[end..], expr);

        let mut legacy = canonical[..6 + kernel_len].to_vec();
        legacy[1] = reach as f64;
        legacy[3] = reach as f64;
        legacy[4] = (reach + 1) as f64;
        for name in inputs {
            let values = df.column(name).unwrap().as_f64().unwrap();
            legacy.extend_from_slice(&values[end - reach..end]);
        }
        legacy.resize(legacy.len() + inputs.len() * (reach + 1), 0.0);
        assert!(!admits_state(&ast, &legacy), "{expr}");
        assert!(execute_resume(&df, &ast, &legacy, end, rows, 0).unwrap().is_none(), "{expr}");
    }
}

#[test]
fn dirty_stochrsi_k_matches_stateless_and_both_checkpoint_paths() {
    let mut close: Vec<_> = (0..6000).map(|i| 100.0 + (i % 31) as f64).collect();
    for row in [0, 31, 32, 3060] { close[row] = f64::NAN; }
    let df = DataFrame::new(vec!["close".into()], vec![Column::f64(close)], None).unwrap();
    let expr = "stochrsi.k:2,13";
    let ast = parse(expr).unwrap();
    let stateless = execute(&df, &ast, Default::default()).unwrap();
    let expected = stateless.as_f64().unwrap();
    assert!(expected.iter().any(|value| value.is_finite()));
    assert!(expected.iter().any(|value| value.is_nan()));

    let cache = execute_for_cache(&df, &ast, Default::default()).unwrap();
    let explicit = execute_with_states_and_anchors_in(&df, &ast, Default::default(), &mut MemoryBudget::host_default()).unwrap();
    for (column, after, before, anchors) in [cache, explicit] {
        assert_bits(column.as_f64().unwrap(), expected, expr);
        assert!(!anchors.is_empty(), "{expr}");
        assert!(admits_state(&ast, &after.unwrap()), "{expr}: terminal");
        assert!(admits_state(&ast, &before.unwrap()), "{expr}: penultimate");
    }
}
