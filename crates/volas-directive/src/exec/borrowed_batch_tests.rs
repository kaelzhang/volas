use super::*;
use crate::parse;

fn frame(close: Column) -> DataFrame {
    let rows = close.len();
    DataFrame::new(
        vec!["close".to_owned(), "open".to_owned()],
        vec![close, Column::f64(vec![1.25; rows])],
        None,
    )
    .unwrap()
}

#[test]
fn borrowed_batch_matches_evaluate_node_and_admits_its_output() {
    let df = frame(
        Column::f64((0..245).map(|row| f64::from(row % 19) / 7.0 - 0.5).collect()),
    );
    for options in [
        IndicatorOptions::default(),
        IndicatorOptions {
            window_clock: volas_compute::Clock::Positions,
            recursive_clock: volas_compute::Clock::Positions,
            nan_policy: volas_core::NanPolicy::Raise,
        },
    ] {
        for expr in ["ma:8", "ma:8@open", "ema:8", "sum:8", "sum:8@open"] {
            let node = parse(expr).unwrap();
            let bound = crate::bind_dataframe(&df, &node).unwrap();
            let mut short = MemoryBudget::with_cap(1);
            let rejected = execute_in(&df, &bound, options, &mut short).unwrap_err();
            assert!(matches!(rejected, ServiceError::Core(VolasError::Memory(_))), "{expr}");
            assert_eq!(short.report().reserved_bytes, 0, "{expr}");

            let direct = execute(&df, &bound, options).unwrap();
            let mut tracked = MemoryBudget::tracked();
            let evaluated = execute_in(&df, &bound, options, &mut tracked).unwrap();
            assert_eq!(direct.len(), df.height(), "{expr}");
            assert_eq!(direct.validity(), evaluated.validity(), "{expr}");
            assert!(direct.as_f64().unwrap().iter().map(|v| v.to_bits())
                .eq(evaluated.as_f64().unwrap().iter().map(|v| v.to_bits())), "{expr}");
            drop(evaluated);
            assert_eq!(tracked.report().reserved_bytes, 0, "{expr}");
        }
    }
}

#[test]
fn borrowed_batch_leaves_other_inputs_and_errors_to_general_evaluation() {
    let df = frame(Column::f64(vec![1.0, 2.0, 4.0, 5.0]));
    let default_options = IndicatorOptions::default();
    let mut budget = MemoryBudget::tracked();
    for expr in ["ma:3,7", "ema:2@(close + 1)", "sum:2@(ma:2)", "sum:2 + 1", "beta:2@close,open"] {
        let node = parse(expr).unwrap();
        let out = execute_in(&df, &node, default_options, &mut budget).unwrap();
        assert_eq!(out.len(), df.height(), "{expr}");
        drop(out);
        assert_eq!(budget.report().reserved_bytes, 0, "{expr}");
    }
    let nested_sum = execute(&df, &parse("sum:2@(ma:2)").unwrap(), default_options).unwrap();
    assert!(!nested_sum.is_valid(1));
    assert_eq!(nested_sum.get_f64(2), 4.5);
    assert_eq!(nested_sum.get_f64(3), 7.5);
    let shifted_sum = execute(&df, &parse("sum:2 + 1").unwrap(), default_options).unwrap();
    assert_eq!(shifted_sum.get_f64(1), 4.0);
    assert_eq!(shifted_sum.get_f64(3), 10.0);

    let missing = execute(&df, &parse("sum:2@missing").unwrap(), default_options).unwrap_err();
    assert!(matches!(missing, ServiceError::Directive(crate::DirectiveError::Directive(ref msg)) if msg.contains("missing")), "{missing:?}");
    assert!(matches!(parse("sum:0"), Err(crate::DirectiveError::Directive(_))));
    assert!(matches!(parse("sum:2@close,open"), Err(crate::DirectiveError::Directive(_))));

    let options = IndicatorOptions {
        recursive_clock: volas_compute::Clock::Positions,
        ..Default::default()
    };
    let node = parse("sum:2@(ma:3,7)").unwrap();
    let error = execute_in(&df, &node, options, &mut MemoryBudget::with_cap(0)).unwrap_err();
    assert!(matches!(error, ServiceError::Directive(crate::DirectiveError::Directive(ref msg)) if msg.contains("recursive_clock=positions")));
}

#[test]
fn borrowed_batch_requires_dense_bounded_raw_f64() {
    let options = IndicatorOptions::default();
    let sum_node = parse("sum:2").unwrap();

    let f32_out = execute(&frame(Column::f32(vec![1.0, 2.0, 4.0])), &sum_node, options).unwrap();
    assert!(!f32_out.is_valid(0));
    assert_eq!(f32_out.get_f64(1), 3.0);
    assert_eq!(f32_out.get_f64(2), 6.0);

    let masked = Column::f64_with(
        vec![1.0, 0.0, 4.0],
        volas_core::Validity::from_valid_iter(3, [true, false, true]).unwrap(),
    ).unwrap();
    let masked_out = execute(&frame(masked), &sum_node, options).unwrap();
    assert!(!masked_out.is_valid(0));
    assert!(!masked_out.is_valid(1));
    assert_eq!(masked_out.get_f64(2), 5.0);

    let nan_out = execute(&frame(Column::f64(vec![1.0, f64::NAN, 4.0])), &sum_node, options).unwrap();
    assert!(!nan_out.is_valid(0));
    assert!(nan_out.is_valid(1) && nan_out.get_f64(1).is_nan());
    assert!(nan_out.is_valid(2) && nan_out.get_f64(2).is_nan());

    let max_out = execute(&frame(Column::f64(vec![1.0, f64::MAX, 4.0])), &sum_node, options).unwrap();
    assert!(!max_out.is_valid(0));
    assert_eq!(max_out.get_f64(1), f64::MAX);
    assert_eq!(max_out.get_f64(2), f64::MAX);

    let mut df = crate::live::LiveFrame::new(frame(Column::f64(vec![1.0, 2.0, 4.0]))).unwrap();
    let cached = parse("close").unwrap();
    df.install_computed("cached", (*cached).clone(), options, &mut MemoryBudget::tracked()).unwrap();
    let node = parse("sum:2@cached").unwrap();
    let bound = crate::bind_frame(&node, &|name| df.frame().has_column(name)).unwrap();
    let cached_out = execute(df.frame(), &bound, options).unwrap();
    assert!(!cached_out.is_valid(0));
    assert_eq!(cached_out.get_f64(1), 3.0);
    assert_eq!(cached_out.get_f64(2), 6.0);
}

#[test]
fn sum_evaluates_sliced_and_derived_inputs_under_budget() {
    let df = frame(Column::f64(vec![1.0, 2.0, 4.0, 8.0]));
    let mut budget = MemoryBudget::tracked();
    let tail = df.slice_rows_funded(1, df.height(), volas_core::SliceMode::ReadOnly, &budget).unwrap();
    let options = IndicatorOptions::default();
    for (text, expected) in [("sum:2", 12.0), ("sum:2@(close + 1)", 14.0)] {
        let node = parse(text).unwrap();
        let result = execute_in(&tail, &node, options, &mut budget).unwrap();
        assert!(!result.is_valid(0), "{text}");
        assert_eq!(result.get_f64(2), expected, "{text}");
        let mut empty = MemoryBudget::with_cap(0);
        let error = execute_in(&tail, &node, options, &mut empty).unwrap_err();
        assert!(matches!(error, ServiceError::Core(VolasError::Memory(_))), "{text}: {error}");
    }
}
