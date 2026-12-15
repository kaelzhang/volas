//! Host-memory admission for cached directive execution, anchor allocation,
//! chain evaluation, prefix checkpoints, raw-checkpoint anchor replay, and resume.

use crate::session_fixtures as session;

use crate::memory_subprocess;
use memory_subprocess::{assert_memory_error, run_in_subprocess};

use volas_core::{Column, DataFrame, VolasError};
use volas_directive::exec::{
    execute, 
};
use session::execute_for_cache;
use session::capture;
use volas_directive::parse;

const HUGE_ROWS: usize = (1usize << 53) - 10;
const HUGE_ANCHOR_ROWS: usize = 1usize << 40;
fn zero_col_frame(height: usize) -> DataFrame {
    DataFrame::from_columns(Vec::new(), Vec::new(), height).unwrap()
}

#[test]
fn cached_exec_recursive_and_marks_refuse_huge_zero_col_frame() {
    if std::env::var_os("VOLAS_CACHED_EXEC_CHILD").is_none() {
        run_in_subprocess(concat!(module_path!(), "::cached_exec_recursive_and_marks_refuse_huge_zero_col_frame").split_once("::").unwrap().1);
        return;
    }
    let huge = zero_col_frame(HUGE_ROWS);
    for expr in [
        "ema:5@(1)",
        "ma:5@(ema:5@(1))",
        "crsi:3,2,10@(1)",
        "mama:0.5,0.05@(1)",
        "sar:0.02,0.2@(1),(1)",
        "mavp:2,10,1@(1),(2)",
    ] {
        let node = parse(expr).unwrap();
        assert_memory_error(execute_for_cache(&huge, &node, Default::default()), expr);
        assert_memory_error(crate::owner_cases::PeriodicCapture::new(&huge, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default()), expr);
    }

    // 2^40 rows: marks alone would be 16 GiB (below 128 GiB RAM), while output is 8 TiB.
    // Admission must reject before building the marks vector.
    let anchor_heavy = zero_col_frame(HUGE_ANCHOR_ROWS);
    for expr in ["rsi:5@(1)", "ema:5@(1)", "ma:5@(ema:5@(1))"] {
        let node = parse(expr).unwrap();
        assert_memory_error(execute_for_cache(&anchor_heavy, &node, Default::default()), expr);
    }
}

#[test]
fn cached_exec_nonrecursive_and_formulas_propagate_memory_error() {
    if std::env::var_os("VOLAS_CACHED_EXEC_CHILD").is_none() {
        run_in_subprocess(concat!(module_path!(), "::cached_exec_nonrecursive_and_formulas_propagate_memory_error").split_once("::").unwrap().1);
        return;
    }
    let huge = zero_col_frame(HUGE_ROWS);
    for expr in [
        "ma:5@(1)",
        "sum:5@(1)",
        "wma:5@(1)",
        "trima:5@(1)",
        "boll.upper:5@(1)",
        "maxindex:5@(1)",
        "beta:5@(1),(1)",
        "correl:5@(1),(1)",
        "avgprice@(1),(1),(1),(1)",
        "bop@(1),(1),(1),(1)",
    ] {
        let node = parse(expr).unwrap();
        assert_memory_error(execute_for_cache(&huge, &node, Default::default()), expr);
        assert_memory_error(crate::owner_cases::PeriodicCapture::new(&huge, &node, Default::default()).run(&mut volas_core::MemoryBudget::host_default()), expr);
        assert_memory_error(execute(&huge, &node, Default::default()), expr);
    }
}

#[test]
fn chain_capture_and_resume_refuse_huge_zero_col_frame() {
    if std::env::var_os("VOLAS_CACHED_EXEC_CHILD").is_none() {
        run_in_subprocess(concat!(module_path!(), "::chain_capture_and_resume_refuse_huge_zero_col_frame").split_once("::").unwrap().1);
        return;
    }
    let small = zero_col_frame(20);
    let huge = zero_col_frame(HUGE_ROWS);

    for expr in ["ema:5@(1)", "ma:5@(1)", "avgprice@(1),(1),(1),(1)", "ma:5@(ema:5@(1))"] {
        let node = parse(expr).unwrap();
        let state = session::capture(&huge, &node, small.height(), Default::default()).unwrap().expect("small state");
        assert!(
            matches!({
                let budget = &mut volas_core::MemoryBudget::host_default();
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&huge, &workspace).with_options(Default::default());
                crate::exec_resume::resume::execute_resume_in(frame, &node, &state, 20..huge.height(), 0, budget)
            }, Err(VolasError::Memory(_))),
            "{expr}: resume over huge zero-column frame must decline without aborting"
        );
    }

    let chain = parse("ma:5@(ema:5@(1))").unwrap();
    assert!(matches!(capture(&huge, &chain, huge.height(), Default::default()), Err(VolasError::Memory(_))));
    assert!(matches!(crate::owner_cases::PeriodicCapture::new(&huge, &chain, Default::default()).run(&mut volas_core::MemoryBudget::host_default()), Err(VolasError::Memory(_))));
}

#[test]
fn combined_output_and_operand_budget_refuses_half_host_height() {
    if std::env::var_os("VOLAS_CACHED_EXEC_CHILD").is_none() {
        run_in_subprocess(concat!(module_path!(), "::combined_output_and_operand_budget_refuses_half_host_height").split_once("::").unwrap().1);
        return;
    }
    let host = usize::try_from(volas_core::host_memory()).unwrap();
    // Each single f64 buffer is ~half host RAM, so output + literal operand exceeds host RAM.
    let half_host_rows = (host / 16) + 2;
    let df = zero_col_frame(half_host_rows);
    for expr in [
        "ema:5@(1)",
        "ma:5@(1)",
        "avgprice@(1),(1),(1),(1)",
        "ma:5@(ema:5@(1))",
        "1 + 1",
    ] {
        let node = parse(expr).unwrap();
        assert_memory_error(execute_for_cache(&df, &node, Default::default()), expr);
        assert_memory_error(execute(&df, &node, Default::default()), expr);
    }
}

#[test]
fn ordinary_zero_column_and_typed_directives_keep_exact_behavior() {
    let df = zero_col_frame(12);
    for expr in [
        "ema:5@(1)",
        "ma:5@(1)",
        "avgprice@(1),(1),(1),(1)",
        "ma:5@(ema:5@(1))",
        "mavp:2,6,1@(1),(2)",
        "style.bullish@(1),(1)",
        "~(1 == 1)",
        "1 + 1",
    ] {
        let node = parse(expr).unwrap();
        let (cached, _, _, _) = execute_for_cache(&df, &node, Default::default()).unwrap();
        let plain = execute(&df, &node, Default::default()).unwrap();
        assert_eq!(cached.len(), 12, "{expr}");
        assert_eq!(cached.dtype(), plain.dtype(), "{expr}");
    }

    // Existing f64 and non-f64 columns, passthrough, and missing-column errors remain intact.
    let typed = DataFrame::new(
        vec!["close".into(), "i".into()],
        vec![Column::f64(vec![1.0; 12]), Column::i64(vec![2; 12])],
        None,
    )
    .unwrap();
    assert_eq!(execute(&typed, &parse("close").unwrap(), Default::default()).unwrap().len(), 12);
    assert_eq!(execute_for_cache(&typed, &parse("ema:5@close").unwrap(), Default::default()).unwrap().0.len(), 12);
    assert_eq!(execute_for_cache(&typed, &parse("ema:5@i").unwrap(), Default::default()).unwrap().0.len(), 12);
    assert!(matches!(
        execute_for_cache(&df, &parse("ema:5").unwrap(), Default::default()),
        Err(VolasError::Directive(message)) if message == "column \"close\" not found"
    ));
    assert!(matches!(
        execute(&df, &parse("close").unwrap(), Default::default()),
        Err(VolasError::Directive(_))
    ));
}
