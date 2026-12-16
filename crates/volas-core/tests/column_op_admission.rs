//! Every row-sized `Column` operation reserves its planned output and scratch
//! before allocating: one byte under the plan refuses it before any row-sized
//! buffer exists, the plan itself admits it, and the plan matches the most bytes
//! the operation holds live at once.
#[path = "support/allocation.rs"]
mod allocation;
use allocation::{measure, measure_peak};
use volas_core::{
    ArithOp, BinOp, BoolOp, CastTarget, ClipBound, CmpOp, Column, ColumnOp, ColumnOpPlan,
    ColumnView, DType, DataFrame, MemoryBudget, NanPolicy, Operand, RankMethod, Reduction,
    ReductionOptions, Scalar, Tz, UnaryOp, VolasError,
};

/// 65536 float64 rows (512 KiB) keep every row-sized buffer — a bool mask
/// included (64 KiB) — so far above the few bytes of bookkeeping beside it
/// (buffer headers, an error message) that they stay under 1% of the plan. Row
/// 3 is missing so the fills and masks have work; the rest step by 0.5 from -7.
const ROWS: usize = 65536;

fn values() -> Column {
    Column::f64_with((0..ROWS).map(|i| i as f64 * 0.5 - 7.0).collect(),
        volas_core::Validity::from_valid_iter(ROWS, (0..ROWS).map(|i| i != 3)).unwrap()).unwrap()
}

fn plan_peak(col: &Column, op: ColumnOp) -> u64 {
    ColumnOpPlan::for_columns(std::slice::from_ref(col), op, op.role()).peak_bytes() as u64
}

/// The coordinator's plan precision: the most bytes held at once never pass the
/// plan by more than 1%, and the plan never passes them by more than 10%.
fn within_plan(peak: u64, live: usize) -> bool {
    let (plan, used) = (peak as f64, live as f64);
    used <= plan * 1.01 && plan <= used * 1.10
}

/// Refused one byte under the plan before allocating anything row-sized (fewer
/// than 1 KiB requested in all, freed or not); admitted at the plan, its
/// simultaneous live peak within [`within_plan`].
fn check(name: &str, peak: u64, run: impl Fn(&mut MemoryBudget) -> volas_core::Result<Column>) {
    let mut short = MemoryBudget::with_cap(Some(peak - 1));
    let (refused, _, bytes) = measure(|| run(&mut short));
    assert!(matches!(refused, Err(VolasError::Memory(ref m)) if m.contains("memory budget")),
        "{name}: {:?}", refused.as_ref().map(Column::len));
    assert!(bytes < 1024, "{name}: {bytes} bytes allocated before the refusal");
    let mut exact = MemoryBudget::with_cap(Some(peak));
    let (out, live) = measure_peak(|| run(&mut exact));
    assert_eq!(out.unwrap_or_else(|e| panic!("{name}: {e}")).len(), ROWS, "{name}");
    assert!(within_plan(peak, live), "{name}: planned {peak} bytes, live peak {live} ({:.4})", live as f64 / peak as f64);
}

/// One column of every storage kind, `ROWS` long: row 3 is missing in the
/// nullable ones and the integers cross zero; each `dense` / `nonzero` twin has
/// no missing cell and no zero, so the paths that build no mask are measured too.
fn every_kind() -> Vec<(&'static str, Column)> {
    let present = |i: usize| i != 3;
    vec![
        ("f64", values()),
        ("dense f64", Column::f64((0..ROWS).map(|i| i as f64 * 0.5 + 0.25).collect())),
        ("f32", Column::f32_with((0..ROWS).map(|i| i as f32 * 0.5 - 7.0).collect(),
            volas_core::Validity::from_valid_iter(ROWS, (0..ROWS).map(present)).unwrap()).unwrap()),
        ("dense f32", Column::f32((0..ROWS).map(|i| (i % 1024) as f32 * 0.5 + 0.25).collect())),
        ("i64", Column::i64((0..ROWS as i64).map(|i| i - 2000).collect())),
        ("nonzero i64", Column::i64((0..ROWS as i64).map(|i| i + 1).collect())),
        ("masked i64", Column::i64_from_options((0..ROWS).map(|i| present(i).then_some(i as i64 - 2000)))),
        ("i32", Column::i32((0..ROWS as i32).map(|i| i - 2000).collect())),
        ("nonzero i32", Column::i32((0..ROWS as i32).map(|i| i + 1).collect())),
        ("masked bool", Column::bool_from_options((0..ROWS).map(|i| present(i).then_some(i % 3 == 0)))),
        ("dense bool", Column::bool((0..ROWS).map(|i| i % 3 == 0).collect())),
        ("datetime", { let values: Vec<_> = (0..ROWS as i64).map(|i| if i == 3 { i64::MIN } else { i * 1_000_000_007 }).collect(); let valid = volas_core::Validity::from_valid_iter(values.len(), values.iter().map(|&value| value != i64::MIN)).unwrap(); Column::datetime_with(values, valid).unwrap() }),
        ("dense datetime", Column::datetime((0..ROWS as i64).map(|i| i * 1_000_000_007).collect()).unwrap()),
        ("str", Column::str_from_options((0..ROWS).map(|i| present(i).then(|| format!("cell-{}", i % 97))))),
        ("dense str", Column::str((0..ROWS).map(|i| format!("cell-{}", i % 97)).collect())),
    ]
}

/// Check `run` against its plan when it succeeds on the host; one that raises
/// must stay inside its plan (an unsupported dtype plans and allocates nothing).
fn check_or_refused(name: &str, peak: u64, run: impl Fn(&mut MemoryBudget) -> volas_core::Result<Column>) {
    match run(&mut MemoryBudget::host_default()) {
        Ok(_) if peak > 0 => check(name, peak, run),
        Ok(out) => assert!(out.len() == ROWS, "{name}: a zero plan produced {} rows", out.len()),
        // A value error (a NaN cast to int, an overflow) is found inside the
        // admitted plan, never past it.
        Err(error) => {
            let (again, live) = measure_peak(|| run(&mut MemoryBudget::host_default()));
            assert!(again.is_err() && live as f64 <= (peak as f64 * 1.01).max(1024.0), "{name}: {error} at {live} live bytes");
        }
    }
}

#[test]
fn unary_float_operations_admit_their_plan_before_allocating() {
    let col = values();
    let bound = |x: f64| Some(ClipBound::Float(x));
    let ops = [
        UnaryOp::Abs,
        UnaryOp::Neg,
        UnaryOp::Round { decimals: 0 },
        UnaryOp::CumSum,
        UnaryOp::CumProd,
        UnaryOp::CumMax,
        UnaryOp::CumMin,
        UnaryOp::Clip { lower: bound(0.0), upper: bound(1.0) },
        UnaryOp::Diff { n: 1 },
        UnaryOp::Shift { n: 1 },
        UnaryOp::FillDir { forward: true },
        UnaryOp::Rank { method: RankMethod::Average, ascending: true, pct: false },
        UnaryOp::NaMask { present: false },
    ];
    let mut empty = MemoryBudget::with_cap(Some(0));
    let refused = col.unary_in_budget(UnaryOp::Not, &mut empty);
    assert!(matches!(refused, Err(VolasError::DType(message)) if message.contains("bitwise operands")));
    assert_eq!(empty.committed(), 0);
    for op in ops {
        let peak = plan_peak(&col, ColumnOp::Unary(op));
        check(&format!("{op:?}"), peak, |budget| col.unary_in_budget(op, budget));
    }
}

#[test]
fn scalar_fill_admits_selected_buffers_for_each_storage_kind() {
    use volas_core::column::selection::{Keep, Replacement, Selection};
    for (name, column) in every_kind() {
        for value in [0.0, 1.0, 1.5] {
            let cell = match column.dtype() {
                DType::F32 => Column::f32(vec![value as f32]),
                DType::I64 if value == 1.0 => Column::i64(vec![1]),
                DType::I32 if value == 1.0 => Column::i32(vec![1]),
                _ => Column::f64(vec![value]),
            };
            let selection = || Selection::new(
                &column, Keep::ValidOrBeyondLimit { limit: None }, Replacement::Cell(&cell),
            );
            let peak = selection().map_or(0, |plan| plan.peak_bytes() as u64);
            check_or_refused(&format!("{name} fill {value}"), peak, |budget| selection()?.execute(budget));
        }
    }
    let column = values();
    let cell = Column::f64(vec![0.0]);
    check("f64 fill", (ROWS * 8) as u64, |budget| {
        Selection::new(&column, Keep::ValidOrBeyondLimit { limit: None }, Replacement::Cell(&cell))?
            .execute(budget)
    });
}

#[test]
fn cumulative_lower_bound_precedes_nan_policy_reads() {
    let col = Column::f64(vec![1.0, f64::NAN]);
    let options = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    for (op, unary) in [
        (Reduction::Sum, UnaryOp::CumSum),
        (Reduction::Prod, UnaryOp::CumProd),
        (Reduction::Min, UnaryOp::CumMin),
        (Reduction::Max, UnaryOp::CumMax),
    ] {
        let peak = plan_peak(&col, ColumnOp::Unary(unary));
        let mut short = MemoryBudget::with_cap(Some(peak));
        { let mut scope = short.scope(); scope.charge_persistent(1, 1, "prior result").unwrap(); scope.commit(); }
        assert!(matches!(col.cumulatively_reduce(op, options, &mut short), Err(VolasError::Memory(_))), "{op:?}");
        assert_eq!(short.committed(), 1);

        let mut exact = MemoryBudget::with_cap(Some(peak));
        assert!(matches!(col.cumulatively_reduce(op, options, &mut exact), Err(VolasError::Value(message))
            if message.contains("contains NaN")), "{op:?}");
        assert_eq!(exact.committed(), 0);
    }
}

#[test]
fn unary_cumulative_refusal_does_not_scan_unknown_float_facts() {
    let col = Column::f64(vec![1.0, f64::NAN]);
    assert_eq!(col.known_has_nan(), None);
    for op in [UnaryOp::CumSum, UnaryOp::CumProd, UnaryOp::CumMin, UnaryOp::CumMax] {
        let mut budget = MemoryBudget::with_cap(Some(0));
        assert!(matches!(col.unary_in_budget(op, &mut budget), Err(VolasError::Memory(_))), "{op:?}");
        assert_eq!(col.known_has_nan(), None, "{op:?}");
    }
}

#[test]
fn cumulative_omit_admits_the_actual_bitmap_after_the_lower_bound() {
    let col = Column::f64(vec![2.0, f64::NAN, 3.0]);
    let options = ReductionOptions { nan_policy: NanPolicy::Omit, ..ReductionOptions::default() };
    for (op, unary, last) in [
        (Reduction::Sum, UnaryOp::CumSum, 5.0),
        (Reduction::Prod, UnaryOp::CumProd, 6.0),
        (Reduction::Min, UnaryOp::CumMin, 2.0),
        (Reduction::Max, UnaryOp::CumMax, 3.0),
    ] {
        let bitmap = size_of::<u64>() as u64;
        let peak = plan_peak(&col, ColumnOp::Unary(unary)) + bitmap;
        let mut short = MemoryBudget::with_cap(Some(peak - 1));
        assert!(matches!(col.cumulatively_reduce(op, options, &mut short), Err(VolasError::Memory(_))), "{op:?}");
        assert_eq!(short.committed(), 0);

        let mut exact = MemoryBudget::with_cap(Some(peak));
        let result = col.cumulatively_reduce(op, options, &mut exact).unwrap();
        assert_eq!(result.validity_mask(true).unwrap(), [true, false, true]);
        assert_eq!(result.get_f64(0), 2.0);
        assert_eq!(result.get_f64(2), last);
        assert_eq!(exact.committed(), col.len() as u128 * size_of::<f64>() as u128 + u128::from(bitmap));
    }
}

#[test]
fn paired_reduction_only_checks_a_guaranteed_workspace_before_classification() {
    let left = Column::f64(vec![f64::NAN, 2.0]);
    let right = Column::f64(vec![1.0, 2.0]);
    let op = Reduction::Corr;
    let peak = (left.len() * 2 * size_of::<f64>()) as u64;
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let mut short = MemoryBudget::with_cap(Some(peak - 1));
    assert!(matches!(left.reduce(op, Some(&right), raise, &mut short), Err(VolasError::Memory(_))));
    let mut exact = MemoryBudget::with_cap(Some(peak));
    assert!(matches!(left.reduce(op, Some(&right), raise, &mut exact), Err(VolasError::Value(_))));

    let mut empty = MemoryBudget::with_cap(Some(0));
    let propagated = left.reduce(op, Some(&right), ReductionOptions::default(), &mut empty);
    assert!(matches!(propagated, Ok(Scalar::F64(value)) if value.is_nan()));
    let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..ReductionOptions::default() };
    assert_eq!(left.reduce(op, Some(&right), omit, &mut empty), Ok(Scalar::NA(DType::F64)));
    assert_eq!(empty.committed(), 0);
}

#[test]
fn float_transforms_admit_before_checking_integer_precision() {
    let col = Column::i64(vec![(1 << 53) + 1]);
    for run in [
        Column::interpolate as fn(&Column, &mut MemoryBudget) -> volas_core::Result<Column>,
        |col, budget| col.math_transform(f64::abs, budget),
    ] {
        let mut short = MemoryBudget::with_cap(Some(7));
        assert!(matches!(run(&col, &mut short), Err(VolasError::Memory(_))));
        assert_eq!(short.committed(), 0);

        let mut exact = MemoryBudget::with_cap(Some(8));
        assert!(matches!(run(&col, &mut exact), Err(VolasError::PrecisionLoss(message))
            if message.contains("outside the float64-exact range")));
        assert_eq!(exact.committed(), 0);
    }
}

#[test]
fn float_arithmetic_admits_its_plan_for_column_and_cell_operands() {
    let col = values();
    let other = Column::f64((0..ROWS).map(|i| (i % 7) as f64 + 0.25).collect());
    let cell = Column::f64(vec![2.0]);
    let operands = [
        ("column", Operand::Column(&other)),
        ("cell", Operand::Cell { cell: &cell, reflected: false }),
        ("reflected cell", Operand::Cell { cell: &cell, reflected: true }),
    ];
    let ops = [ArithOp::Bin(BinOp::Add), ArithOp::Bin(BinOp::Sub), ArithOp::Bin(BinOp::Mul), ArithOp::Div, ArithOp::FloorDiv];
    for (side, rhs) in operands {
        for op in ops {
            let peak = plan_peak(&col, col.arith_op(rhs, op));
            check(&format!("{op:?} {side}"), peak, |budget| col.arith_in_budget(rhs, op, budget));
        }
        let peak = col.plan_comparison(rhs).unwrap().peak_bytes() as u64;
        check(&format!("compare {side}"), peak, |budget| col.compare_in_budget(rhs, CmpOp::Lt, budget));
        assert_eq!(plan_peak(&col, ColumnOp::Logical { rhs: Some(DType::F64) }), 0);
        for op in [BoolOp::And, BoolOp::Or, BoolOp::Xor] {
            let mut budget = MemoryBudget::with_cap(Some(0));
            let (result, live) = measure_peak(|| col.logical_in_budget(rhs, op, &mut budget));
            let err = result.unwrap_err();
            assert!(matches!(
                err, VolasError::DType(ref text) if text == "bitwise operands require boolean or integer dtype"
            ), "{op:?} {side}: {err:?}");
            assert_eq!(budget.committed(), 0);
            assert!(live <= 1024, "{op:?} {side}: {live} live bytes");
        }
    }
}

#[test]
fn integer_arithmetic_plans_its_operand_conversions() {
    // int32 + int64 computes in int64: the int32 side is widened into one
    // row-sized buffer, the int64 side is read in place.
    let narrow = Column::i32((0..ROWS as i32).collect());
    let wide = Column::i64((0..ROWS as i64).map(|i| i - 9).collect());
    let op = ArithOp::Bin(BinOp::Add);
    let rhs = Operand::Column(&wide);
    let peak = plan_peak(&narrow, narrow.arith_op(rhs, op));
    assert_eq!(peak, (ROWS * 8 * 2) as u64);
    check("int32 + int64", peak, |budget| narrow.arith_in_budget(rhs, op, budget));
}

#[test]
fn a_frame_refuses_its_combined_outputs_before_producing_a_column() {
    // One 2-million-row float64 column (16 MB) shared by just enough columns
    // that their absolute values together pass the host's physical memory,
    // while the shared input itself stays small.
    let rows = 2_000_000;
    let shared = Column::f64(vec![1.5; rows]);
    let width = (volas_core::host_memory() / (rows as u64 * 8) + 1) as usize;
    let names = (0..width).map(|j| format!("c{j}")).collect();
    let frame = DataFrame::new(names, vec![shared; width], None).unwrap();
    let mut produced = 0;
    // The kernel only counts its calls: the refusal must come before any.
    let mut budget = MemoryBudget::host_default();
    let out = frame.map_columns(ColumnOp::Unary(UnaryOp::Abs), "absolute frame bytes", &mut budget, |_, c| {
        produced += 1;
        Ok::<_, VolasError>(c.clone())
    });
    assert!(matches!(out, Err(VolasError::Memory(ref m)) if m.contains("physical memory")), "{out:?}");
    assert_eq!(produced, 0);
}

fn same_bits(a: &Column, b: &Column) -> bool {
    if a.validity_mask(true).unwrap() != b.validity_mask(true).unwrap() {
        return false;
    }
    match (a.view(), b.view()) {
        (ColumnView::F64(x, _), ColumnView::F64(y, _)) => x.iter().zip(y.iter()).enumerate().all(|(row, (p, q))| !a.is_valid(row) || p.to_bits() == q.to_bits()),
        (ColumnView::F32(x, _), ColumnView::F32(y, _)) => x.iter().zip(y.iter()).enumerate().all(|(row, (p, q))| !a.is_valid(row) || p.to_bits() == q.to_bits()),
        _ => a.equals(b),
    }
}

/// A cell read in place gives the bits a repeated column gives: the same dtype,
/// values, NaN payloads, signed zeros, missing cells and errors.
#[test]
fn a_cell_operand_matches_the_repeated_column_bit_for_bit() {
    let float = Column::f64(vec![-0.0, 0.0, 1.5, -2.5, f64::NAN, f64::INFINITY, 7.0]);
    let float32 = Column::f32(vec![-0.0, 0.0, 1.5, -2.5, f32::NAN, f32::INFINITY, 7.0]);
    let int = Column::i64_from_options([Some(-7), Some(0), Some(i64::MAX), None, Some(3), Some(i64::MIN), Some(9)]);
    let int32 = Column::i32(vec![-7, 0, i32::MAX, 5, 3, i32::MIN, 9]);
    let flags = Column::bool_from_options([Some(true), Some(false), None, Some(true), Some(false), Some(true), None]);
    let columns = [&float, &float32, &int, &int32, &flags];
    let cells = [
        Column::f64(vec![0.0]),
        Column::f64(vec![-3.0]),
        Column::f64(vec![f64::NAN]),
        Column::f32(vec![2.0]),
        Column::i64(vec![2]),
        Column::i64(vec![0]),
        Column::i64(vec![-1]),
        Column::i32(vec![3]),
        Column::bool(vec![true]),
        Column::na_of(volas_core::DType::I64, 1).unwrap(),
        Column::na_of(volas_core::DType::Bool, 1).unwrap(),
    ];
    let arith = [ArithOp::Bin(BinOp::Add), ArithOp::Bin(BinOp::Sub), ArithOp::Bin(BinOp::Mul), ArithOp::Div, ArithOp::FloorDiv];
    let same = |name: &str, got: volas_core::Result<Column>, want: volas_core::Result<Column>| match (got, want) {
        (Ok(g), Ok(w)) => assert!(g.dtype() == w.dtype() && same_bits(&g, &w), "{name}: {g:?} vs {w:?}"),
        (Err(g), Err(w)) => assert_eq!(g.to_string(), w.to_string(), "{name}"),
        (g, w) => panic!("{name}: {g:?} vs {w:?}"),
    };
    for col in columns {
        for cell in &cells {
            let repeated = cell.repeat_first(col.len()).unwrap();
            let name = |what: String| format!("{:?} {what} {:?}", col.dtype(), cell);
            for op in arith {
                let host = MemoryBudget::host_default;
                let right = Operand::Cell { cell, reflected: false };
                let left = Operand::Cell { cell, reflected: true };
                same(&name(format!("{op:?}")), col.arith_in_budget(right, op, &mut host()), col.arith_in_budget(Operand::Column(&repeated), op, &mut host()));
                same(&name(format!("reflected {op:?}")), col.arith_in_budget(left, op, &mut host()), repeated.arith_in_budget(Operand::Column(col), op, &mut host()));
            }
            if !cell.is_valid(0) {
                continue;
            }
            for op in [CmpOp::Eq, CmpOp::Ne, CmpOp::Lt, CmpOp::Le, CmpOp::Gt, CmpOp::Ge] {
                let right = Operand::Cell { cell, reflected: false };
                same(&name(format!("{op:?}")), col.compare(right, op), col.compare(&repeated, op));
            }
        }
        for truth in [Some(true), Some(false), None] {
            let cell = Column::bool_from_options([truth]);
            let repeated = cell.repeat_first(col.len()).unwrap();
            for op in [BoolOp::And, BoolOp::Or, BoolOp::Xor] {
                let right = Operand::Cell { cell: &cell, reflected: false };
                same(&format!("{:?} {op:?} {truth:?}", col.dtype()), col.logical(right, op), col.logical(&repeated, op));
            }
        }
    }
}

#[test]
fn a_frame_maps_its_columns_inside_one_admission_and_returns_the_kernel_error() {
    // Two hand-built columns: the mapped frame holds each column's absolute
    // values; a kernel error is returned as the inner result.
    let frame = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![-1.5, 2.0]), Column::i64(vec![-3, 4])],
        None,
    )
    .unwrap();
    let op = ColumnOp::Unary(UnaryOp::Abs);
    let mut budget = MemoryBudget::host_default();
    let out = frame.map_columns(op, "absolute frame bytes", &mut budget, |_, c| c.abs()).unwrap().unwrap();
    assert_eq!(out[0].as_f64().unwrap(), &[1.5, 2.0]);
    assert_eq!(out[1].as_i64().unwrap(), &[3, 4]);
    let refused = frame.map_columns(op, "absolute frame bytes", &mut budget, |pos, c| {
        if pos == 1 { Err("second column") } else { Ok(c.clone()) }
    });
    assert_eq!(refused.unwrap().unwrap_err(), "second column");
}

#[test]
fn an_operation_computed_elsewhere_runs_under_its_own_plan() {
    // Every planned operation that mints output names its storage in a refusal: its
    // plan, admitted against an empty budget, is refused under that role before the
    // named operation runs.
    let values = Column::f64(vec![0.25, 4.0]);
    let flags = Column::bool_from_options([Some(true), None]);
    let ops = [
        (&values, ColumnOp::Interpolate, "interpolated values"),
        (&values, ColumnOp::IsIn, "membership values"),
        (&values, ColumnOp::Compare, "compared values"),
        (&flags, ColumnOp::Logical { rhs: Some(DType::Bool) }, "logical values"),
    ];
    for (col, op, role) in ops {
        assert_eq!(op.role(), role);
        let plan = ColumnOpPlan::for_columns(std::slice::from_ref(col), op, op.role());
        assert!(plan.peak_bytes() > 0, "{op:?} mints its output");
        let mut empty_budget = MemoryBudget::with_cap(Some(0));
        let mut scope = empty_budget.scope();
        match plan.admit(&mut scope) {
            Err(VolasError::Memory(message)) => assert!(message.contains(role), "{op:?}: {message}"),
            Err(other) => panic!("{op:?}: {other}"),
            Ok(_) => panic!("{op:?} admitted against an empty budget"),
        }
    }
    // A cast and an ingestion name their own storage through the target's action.
    let ingest = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc };
    assert_eq!(ingest.role(), "datetime values");
    assert_eq!(CastTarget::DType(DType::F32).role(), "cast values");
    let refused = values.astype_in_budget(ingest, &mut MemoryBudget::with_cap(Some(0)));
    assert!(matches!(&refused, Err(VolasError::Memory(m)) if m.contains("datetime values")), "{refused:?}");
}

#[test]
fn text_arithmetic_plans_nothing_and_raises_before_allocating() {
    // A str operand has no arithmetic: the plan reserves nothing and the kernel
    // raises its dtype error.
    let text = Column::str(vec!["a".into(), "b".into()]);
    let op = ArithOp::Bin(BinOp::Add);
    let rhs = Operand::Column(&text);
    assert_eq!(plan_peak(&text, text.arith_op(rhs, op)), 0);
    let (out, _, bytes) = measure(|| text.arith_in_budget(rhs, op, &mut MemoryBudget::with_cap(Some(0))));
    assert!(matches!(out, Err(VolasError::DType(_))), "{out:?}");
    assert!(bytes < 1024, "{bytes}");
}

#[test]
fn unary_operations_admit_their_plan_on_every_storage_kind() {
    let ops = [
        UnaryOp::Abs,
        UnaryOp::Neg,
        UnaryOp::Not,
        UnaryOp::Round { decimals: -1 },
        UnaryOp::CumSum,
        UnaryOp::CumMax,
        UnaryOp::CumMin,
        UnaryOp::Clip { lower: Some(ClipBound::Float(0.5)), upper: None },
        UnaryOp::Clip { lower: Some(ClipBound::Integer(-3)), upper: Some(ClipBound::Integer(5)) },
        UnaryOp::Diff { n: 2 },
        UnaryOp::Shift { n: -2 },
        UnaryOp::FillDir { forward: false },
        UnaryOp::Rank { method: RankMethod::Dense, ascending: false, pct: true },
        UnaryOp::NaMask { present: true },
    ];
    for (kind, col) in every_kind() {
        for op in ops {
            let peak = plan_peak(&col, ColumnOp::Unary(op));
            check_or_refused(&format!("{kind} {op:?}"), peak, |budget| col.unary_in_budget(op, budget));
        }
    }
}

#[test]
fn binary_operations_admit_their_plan_for_every_operand_shape() {
    // Every left dtype against every right dtype, as a column, a cell and a
    // reflected cell, with and without a validity mask on either side.
    let kinds = every_kind();
    let arith = [ArithOp::Bin(BinOp::Add), ArithOp::Bin(BinOp::Sub), ArithOp::Bin(BinOp::Mul), ArithOp::Div, ArithOp::FloorDiv];
    for (left, col) in &kinds {
        for (right, other) in &kinds {
            let cell = other.take(&[5]).unwrap();
            let operands = [
                ("column", Operand::Column(other)),
                ("cell", Operand::Cell { cell: &cell, reflected: false }),
                ("reflected cell", Operand::Cell { cell: &cell, reflected: true }),
            ];
            for (side, rhs) in operands {
                for op in arith {
                    let peak = plan_peak(col, col.arith_op(rhs, op));
                    check_or_refused(&format!("{left} {op:?} {right} {side}"), peak, |budget| col.arith_in_budget(rhs, op, budget));
                }
                let peak = col.plan_comparison(rhs).map_or(0, |plan| plan.peak_bytes() as u64);
                check_or_refused(&format!("{left} < {right} {side}"), peak, |budget| col.compare_in_budget(rhs, CmpOp::Lt, budget));
                let peak = plan_peak(col, ColumnOp::Logical { rhs: Some(other.dtype()) });
                check_or_refused(&format!("{left} ^ {right} {side}"), peak, |budget| col.logical_in_budget(rhs, BoolOp::Xor, budget));
            }
        }
    }
}

#[test]
fn mixed_bool_and_integer_bitwise_operands_have_no_output_plan() {
    let flags = Column::bool(vec![true]);
    let ints = Column::i32(vec![2]);
    for (left, right) in [(&flags, &ints), (&ints, &flags)] {
        assert_eq!(plan_peak(left, ColumnOp::Logical { rhs: Some(right.dtype()) }), 0);
    }
}

#[test]
fn integer_floor_division_by_a_present_zero_admits_its_float_promotion() {
    let ints = Column::i64_from_options((0..ROWS).map(|i| (i != 3).then_some(i as i64 - 2000)));
    let zero = Column::i64(vec![0]);
    let rhs = Operand::Cell { cell: &zero, reflected: false };
    let peak = plan_peak(&ints, ints.arith_op(rhs, ArithOp::FloorDiv));
    check("int64 // 0", peak, |budget| ints.arith_in_budget(rhs, ArithOp::FloorDiv, budget));
}
