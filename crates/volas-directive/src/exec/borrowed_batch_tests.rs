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
fn borrowed_batch_matches_the_planned_values_and_admits_its_output() {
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
            let bound = crate::bind::bind_for_execution(&df, &node).unwrap();
            let ws = MemoryBudget::host_default().workspace("test");
            let frame = Frame::new(&df, &ws).with_origin(391).with_options(options);
            let mut short = MemoryBudget::with_cap(Some(1));
            let rejected = execute_borrowed_batch(frame, bound.node(), &mut short).unwrap();
            assert!(matches!(rejected, Err(VolasError::Memory(_))), "{expr}");
            assert_eq!(short.committed(), 0, "{expr}");

            let direct = execute(&df, &bound, options).unwrap();
            // Nonzero residency forces admission through the directive plan.
            let planned = execute_with_resident(&df, &bound, options, 1).unwrap();
            assert_eq!(direct.validity(), planned.validity(), "{expr}");
            assert!(direct.as_f64().unwrap().iter().map(|v| v.to_bits())
                .eq(planned.as_f64().unwrap().iter().map(|v| v.to_bits())), "{expr}");
        }
    }
}

#[test]
fn borrowed_batch_leaves_other_inputs_and_errors_to_the_plan() {
    let df = frame(Column::f64(vec![1.0, 2.0, 4.0, 5.0]));
    let ws = MemoryBudget::host_default().workspace("test");
    let frame = Frame::new(&df, &ws);
    let mut budget = MemoryBudget::host_default();
    for expr in ["ma:3,7", "ema:2@(close + 1)", "sum:2@(ma:2)", "sum:2@missing", "sum:2 + 1", "beta:2@close,open"] {
        let node = parse(expr).unwrap();
        let bound = crate::bind::bind_for_execution(&df, &node).unwrap();
        assert!(execute_borrowed_batch(frame, bound.node(), &mut budget).is_none(), "{expr}");
    }
    assert!(matches!(parse("sum:0"), Err(VolasError::Directive(_))));
    assert!(matches!(parse("sum:2@close,open"), Err(VolasError::Directive(_))));

    let options = IndicatorOptions {
        recursive_clock: volas_compute::Clock::Positions,
        ..Default::default()
    };
    let node = parse("sum:2@(ma:3,7)").unwrap();
    let error = execute_with_resident(&df, &node, options, u128::MAX).unwrap_err();
    assert!(matches!(error, VolasError::Directive(msg) if msg.contains("recursive_clock=positions")));
}

#[test]
fn borrowed_batch_requires_dense_bounded_raw_f64() {
    for close in [
        Column::f32(vec![1.0, 2.0, 4.0]),
        Column::f64_with(
            vec![1.0, 0.0, 4.0],
            volas_core::Validity::from_valid_iter(3, [true, false, true]).unwrap(),
        ).unwrap(),
        Column::f64(vec![1.0, f64::NAN, 4.0]),
        Column::f64(vec![1.0, f64::MAX, 4.0]),
    ] {
        let df = frame(close);
        let node = parse("sum:2").unwrap();
        let bound = crate::bind::bind_for_execution(&df, &node).unwrap();
        let ws = MemoryBudget::host_default().workspace("test");
        assert!(execute_borrowed_batch(Frame::new(&df, &ws), bound.node(), &mut MemoryBudget::host_default()).is_none());
    }

    let mut df = crate::live::LiveFrame::new(frame(Column::f64(vec![1.0, 2.0, 4.0]))).unwrap();
    let options = IndicatorOptions::default();
    let cached = parse("close").unwrap();
    crate::frame_runtime::PreparedCache::prepare_in(&df, &cached, "cached", 0, options, &mut volas_core::MemoryBudget::host_default())
        .unwrap().publish_in(&mut df, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let node = parse("sum:2@cached").unwrap();
    let bound = crate::bind_frame(&node, &|name| df.frame().has_column(name)).unwrap();
    let ws = MemoryBudget::host_default().workspace("test");
    assert!(execute_borrowed_batch(Frame::new(df.frame(), &ws).with_proof(&df), bound.node(), &mut MemoryBudget::host_default()).is_none());
    assert_eq!(execute(df.frame(), &bound, options).unwrap().get_f64(2), 6.0);
}

#[test]
fn sum_plans_sliced_and_owned_derived_inputs() {
    let df = frame(Column::f64(vec![1.0, 2.0, 4.0, 8.0]));
    let ws = volas_core::MemoryBudget::host_default().workspace("frame slice");
    let (tail, resident) = df.slice_data_for_execution(1, df.height(), &ws, 0).unwrap();
    assert!(resident > 0);
    let options = IndicatorOptions::default();
    for (text, expected) in [("sum:2", 12.0), ("sum:2@(close + 1)", 14.0)] {
        let node = parse(text).unwrap();
        let result = execute_with_resident(&tail, &node, options, resident).unwrap();
        assert!(!result.is_valid(0), "{text}");
        assert_eq!(result.get_f64(2), expected, "{text}");
        let error = execute_with_resident(&tail, &node, options, u128::MAX).unwrap_err();
        assert!(matches!(error, VolasError::Memory(_)), "{text}: {error}");
    }
}
