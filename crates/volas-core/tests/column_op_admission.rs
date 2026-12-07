//! Every row-sized `Column` operation reserves its planned output and scratch
//! before allocating: one byte under the plan refuses it before any row-sized
//! buffer exists, the plan itself admits it, and the plan matches what the
//! operation allocates.
#[path = "support/allocation.rs"]
mod allocation;
use allocation::measure;
use volas_core::{
    stats::RankMethod, ArithOp, BinOp, BoolOp, ClipBound, CmpOp, Column, ColumnOp, ColumnOpPlan, ColumnView,
    DataFrame, MemoryBudget, Operand, UnaryOp, VolasError,
};

/// 4096 float64 rows (32 KiB) keep every row-sized buffer far above the few
/// bytes of bookkeeping (buffer headers, an error message) beside it. Row 3 is
/// missing so the fills and masks have work; the rest step by 0.5 from -7.
const ROWS: usize = 4096;

fn values() -> Column {
    Column::f64((0..ROWS).map(|i| if i == 3 { f64::NAN } else { i as f64 * 0.5 - 7.0 }).collect())
}

fn plan_peak(col: &Column, op: ColumnOp) -> u64 {
    ColumnOpPlan::for_columns(std::slice::from_ref(col), op, op.role()).peak_bytes() as u64
}

/// Refused one byte under the plan with nothing row-sized allocated; admitted at
/// the plan, allocating within 10% of it either way.
fn check(name: &str, peak: u64, run: impl Fn(&mut MemoryBudget) -> volas_core::Result<Column>) {
    let mut short = MemoryBudget::with_cap(Some(peak - 1));
    let (refused, _, bytes) = measure(|| run(&mut short));
    assert!(matches!(refused, Err(VolasError::Memory(ref m)) if m.contains("memory budget")), "{name}: {refused:?}");
    assert!(bytes < 1024, "{name}: {bytes} bytes allocated before the refusal");
    let mut exact = MemoryBudget::with_cap(Some(peak));
    let (out, _, bytes) = measure(|| run(&mut exact));
    assert_eq!(out.unwrap_or_else(|e| panic!("{name}: {e}")).len(), ROWS, "{name}");
    let (plan, used) = (peak as f64, bytes as f64);
    assert!(used <= plan * 1.10 && plan <= used * 1.10, "{name}: planned {peak} bytes, allocated {bytes}");
}

#[test]
fn unary_float_operations_admit_their_plan_before_allocating() {
    let col = values();
    let bound = |x: f64| Some(ClipBound::Float(x));
    let ops = [
        UnaryOp::Abs,
        UnaryOp::Neg,
        UnaryOp::Not,
        UnaryOp::Round { decimals: 0 },
        UnaryOp::CumSum,
        UnaryOp::CumProd,
        UnaryOp::CumMax,
        UnaryOp::CumMin,
        UnaryOp::Clip { lower: bound(0.0), upper: bound(1.0) },
        UnaryOp::Diff { n: 1 },
        UnaryOp::Shift { n: 1 },
        UnaryOp::FillDir { forward: true },
        UnaryOp::FillNa { value: 0.0 },
        UnaryOp::Rank { method: RankMethod::Average, ascending: true, pct: false, na_top: None },
        UnaryOp::NaMask { present: false },
    ];
    for op in ops {
        let peak = plan_peak(&col, ColumnOp::Unary(op));
        check(&format!("{op:?}"), peak, |budget| col.unary_in_budget(op, budget));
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
            let peak = plan_peak(&col, ColumnOp::Arith { op, rhs: rhs.shape() });
            check(&format!("{op:?} {side}"), peak, |budget| col.arith_in_budget(rhs, op, budget));
        }
        let peak = plan_peak(&col, ColumnOp::Compare);
        check(&format!("compare {side}"), peak, |budget| col.compare_in_budget(rhs, CmpOp::Lt, budget));
        let peak = plan_peak(&col, ColumnOp::Logical);
        check(&format!("logical {side}"), peak, |budget| col.logical_in_budget(rhs, BoolOp::Or, budget));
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
    let peak = plan_peak(&narrow, ColumnOp::Arith { op, rhs: rhs.shape() });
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
    let out = frame.map_columns(ColumnOp::Unary(UnaryOp::Abs), "absolute frame bytes", |_, c| {
        produced += 1;
        Ok::<_, VolasError>(c.clone())
    });
    assert!(matches!(out, Err(VolasError::Memory(ref m)) if m.contains("physical memory")), "{out:?}");
    assert_eq!(produced, 0);
}

fn same_bits(a: &Column, b: &Column) -> bool {
    match (a.view(), b.view()) {
        (ColumnView::F64(x), ColumnView::F64(y)) => x.iter().zip(y.iter()).all(|(p, q)| p.to_bits() == q.to_bits()),
        (ColumnView::F32(x), ColumnView::F32(y)) => x.iter().zip(y.iter()).all(|(p, q)| p.to_bits() == q.to_bits()),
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
    let out = frame.map_columns(op, "absolute frame bytes", |_, c| c.abs()).unwrap().unwrap();
    assert_eq!(out[0].as_f64().unwrap(), &[1.5, 2.0]);
    assert_eq!(out[1].as_i64().unwrap(), &[3, 4]);
    let refused = frame.map_columns(op, "absolute frame bytes", |pos, c| {
        if pos == 1 { Err("second column") } else { Ok(c.clone()) }
    });
    assert_eq!(refused.unwrap().unwrap_err(), "second column");
}

#[test]
fn an_operation_computed_elsewhere_runs_under_its_own_plan() {
    // Every planned operation names its storage in a refusal, and `admit_op`
    // returns the kernel's own result inside the admission.
    let col = Column::f64(vec![0.25, 4.0]);
    let window = ColumnOp::WindowAgg { output: volas_core::WindowOutputKind::F64, pad: 0, other: None };
    let ops = [
        (ColumnOp::Astype(volas_core::DType::F32), "cast values"),
        (ColumnOp::Interpolate, "interpolated values"),
        (ColumnOp::FloatMap, "transformed values"),
        (ColumnOp::IsIn, "membership values"),
        (ColumnOp::Compare, "compared values"),
        (ColumnOp::Logical, "logical values"),
        (window, "windowed values"),
    ];
    for (op, role) in ops {
        assert_eq!(op.role(), role);
        assert_eq!(col.admit_op(op, |_| Err::<Column, _>("kernel")).unwrap(), Err("kernel"));
    }
    let sqrt = col.admit_op(ColumnOp::FloatMap, |c| {
        Ok::<_, VolasError>(Column::f64(c.f64_domain("sqrt")?.iter().map(|x| x.sqrt()).collect()))
    });
    assert_eq!(sqrt.unwrap().unwrap().as_f64().unwrap(), &[0.5, 2.0]);
}

#[test]
fn text_arithmetic_plans_nothing_and_raises_before_allocating() {
    // A str operand has no arithmetic: the plan reserves nothing and the kernel
    // raises its dtype error.
    let text = Column::str(vec!["a".into(), "b".into()]);
    let op = ArithOp::Bin(BinOp::Add);
    let rhs = Operand::Column(&text);
    assert_eq!(plan_peak(&text, ColumnOp::Arith { op, rhs: rhs.shape() }), 0);
    let (out, _, bytes) = measure(|| text.arith_in_budget(rhs, op, &mut MemoryBudget::with_cap(Some(0))));
    assert!(matches!(out, Err(VolasError::DType(_))), "{out:?}");
    assert!(bytes < 1024, "{bytes}");
}
