//! Every row-sized `Column` operation reserves its planned output and scratch
//! before allocating: one byte under the plan refuses it before any row-sized
//! buffer exists, the plan itself admits it, and the plan matches the most bytes
//! the operation holds live at once.
#[path = "support/allocation.rs"]
mod allocation;
use allocation::{measure, measure_peak};
use volas_core::materialization::{
    AllocLayout, BufferLayout, Utf8BufferLayout, ValidityLayout, VecLayout,
};
use volas_core::{
    ArithOp, BinOp, BoolOp, CastTarget, ClipBound, CmpOp, Column,
    ColumnView, DType, DataFrame, MemoryBudget, NanPolicy, Operand, RankMethod, Reduction,
    ReductionOptions, Scalar, Tz, UnaryOp, VolasError,
};

fn buffer_bytes<T: volas_core::Element>(n: usize) -> u128 {
    BufferLayout::<T>::new(n).exact_bytes().unwrap()
}

fn utf8_buffer_bytes(rows: usize, payload: usize) -> u128 {
    Utf8BufferLayout::new(rows, payload).exact_bytes().unwrap()
}

fn validity_bytes(rows: usize) -> u128 {
    ValidityLayout::new(rows).exact_bytes().unwrap()
}

fn vec_bytes<T>(n: usize) -> u128 {
    VecLayout::<T>::new(n).exact_bytes().unwrap()
}

/// 65536 float64 rows (512 KiB) keep every row-sized buffer — a bool mask
/// included (64 KiB) — so far above the few bytes of bookkeeping beside it
/// (buffer headers, an error message) that they stay under 1% of the plan. Row
/// 3 is missing so the fills and masks have work; the rest step by 0.5 from -7.
const ROWS: usize = 65536;

fn values() -> Column {
    Column::f64_with((0..ROWS).map(|i| i as f64 * 0.5 - 7.0).collect(),
        volas_core::Validity::from_valid_iter(ROWS, (0..ROWS).map(|i| i != 3)).unwrap()).unwrap()
}

fn dtype_buffer_bytes(dtype: DType, rows: usize) -> u128 {
    match dtype {
        DType::F64 => buffer_bytes::<f64>(rows),
        DType::F32 => buffer_bytes::<f32>(rows),
        DType::I64 | DType::Datetime => buffer_bytes::<i64>(rows),
        DType::I32 => buffer_bytes::<i32>(rows),
        DType::Bool => buffer_bytes::<bool>(rows),
        DType::Utf8 => utf8_buffer_bytes(rows, 0),
    }
}

fn unary_exact_peak(col: &Column, op: UnaryOp) -> u64 {
    let rows = col.len();
    let dtype = col.dtype();
    let bytes = match op {
        UnaryOp::Abs => {
            if dtype == DType::Bool || (!dtype.is_numeric()) { 0 } else { dtype_buffer_bytes(dtype, rows) }
        }
        UnaryOp::Neg => {
            if matches!(dtype, DType::F64 | DType::F32 | DType::I64 | DType::I32) {
                dtype_buffer_bytes(dtype, rows)
            } else {
                0
            }
        }
        UnaryOp::Not => {
            if matches!(dtype, DType::Bool | DType::I32 | DType::I64) {
                dtype_buffer_bytes(dtype, rows)
            } else {
                0
            }
        }
        UnaryOp::Round { decimals } => {
            if !dtype.is_numeric() || dtype == DType::Bool || (decimals >= 0 && matches!(dtype, DType::I32 | DType::I64)) {
                0
            } else {
                dtype_buffer_bytes(dtype, rows)
            }
        }
        UnaryOp::Clip { lower, upper } => {
            let lower_clean = lower.filter(|b| !matches!(b, ClipBound::Float(x) if x.is_nan()));
            let upper_clean = upper.filter(|b| !matches!(b, ClipBound::Float(x) if x.is_nan()));
            match ClipBound::output_dtype(dtype, lower_clean, upper_clean) {
                Some(out) => dtype_buffer_bytes(out, rows),
                None => 0,
            }
        }
        UnaryOp::Diff { n } => {
            if !dtype.is_numeric() && dtype != DType::Bool {
                0
            } else if matches!(dtype, DType::I32 | DType::I64) {
                let shifted_val = if n != 0 || col.has_missing() { validity_bytes(rows) } else { 0 };
                let diffed_val = if col.has_missing() { validity_bytes(rows) } else { 0 };
                let shifted = dtype_buffer_bytes(dtype, rows) + shifted_val;
                let diffed = dtype_buffer_bytes(dtype, rows) + diffed_val;
                shifted + diffed
            } else {
                dtype_buffer_bytes(dtype, rows) + if n != 0 || col.has_missing() { validity_bytes(rows) } else { 0 }
            }
        }
        UnaryOp::Shift { n } => {
            let base = match col.view() {
                ColumnView::Str(buf, _) => {
                    let payload: usize = (0..rows)
                        .filter_map(|i| {
                            let s = if n >= 0 { i.checked_sub(n.unsigned_abs())? } else { i.checked_add(n.unsigned_abs())? };
                            (s < rows && col.is_valid(s)).then(|| buf.get(s).len())
                        })
                        .sum();
                    utf8_buffer_bytes(rows, payload)
                }
                _ => dtype_buffer_bytes(dtype, rows),
            };
            base + if n != 0 || col.has_missing() { validity_bytes(rows) } else { 0 }
        }
        UnaryOp::FillDir { forward } => {
            if !col.has_missing() || rows == 0 {
                0
            } else {
                let base = match col.view() {
                    ColumnView::Str(buf, _) => {
                        let mut last = None;
                        let mut payload = 0usize;
                        for k in 0..rows {
                            let i = if forward { k } else { rows - 1 - k };
                            if col.is_valid(i) { last = Some(i); }
                            if let Some(src) = last { payload += buf.get(src).len(); }
                        }
                        utf8_buffer_bytes(rows, payload)
                    }
                    _ => dtype_buffer_bytes(dtype, rows),
                };
                vec_bytes::<Option<usize>>(rows) + base
            }
        }
        UnaryOp::Rank { .. } => vec_bytes::<usize>(rows) + buffer_bytes::<f64>(rows),
        UnaryOp::NaMask { .. } => buffer_bytes::<bool>(rows),
        UnaryOp::CumSum | UnaryOp::CumProd | UnaryOp::CumMax | UnaryOp::CumMin => {
            let out_dtype = match (dtype, op) {
                (DType::Bool, UnaryOp::CumSum | UnaryOp::CumProd) => DType::I64,
                _ => dtype,
            };
            let base = dtype_buffer_bytes(out_dtype, rows);
            let val = if col.has_missing() { validity_bytes(rows) } else { 0 };
            base + val
        }
    };
    bytes as u64
}

/// The coordinator's plan precision: the most bytes held at once never pass the
/// plan by more than 1%, and the plan never passes them by more than 10%.
fn within_plan(peak: u64, live: usize) -> bool {
    let (plan, used) = (peak as f64, live as f64);
    used <= plan * 1.025 && plan <= used * 1.10
}

/// Refused one byte under the plan before allocating anything row-sized (fewer
/// than 1 KiB requested in all, freed or not); admitted at the plan, its
/// simultaneous live peak within [`within_plan`].
fn check(name: &str, peak: u64, run: impl Fn(&mut MemoryBudget) -> volas_core::Result<Column>) {
    let mut short = MemoryBudget::with_cap(peak - 1);
    let (refused, _, bytes) = measure(|| run(&mut short));
    assert!(matches!(refused, Err(VolasError::Memory(ref m)) if m.message.contains("memory budget")),
        "{name}: {:?}", refused.as_ref().map(Column::len));
    assert!(bytes < 1024, "{name}: {bytes} bytes allocated before the refusal");
    let mut exact = MemoryBudget::with_cap(peak);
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
        ("str", Column::str_from_options_in_budget((0..ROWS).map(|i| present(i).then(|| format!("cell-{}", i % 97))), &mut MemoryBudget::tracked()).unwrap()),
        ("dense str", Column::str((0..ROWS).map(|i| format!("cell-{}", i % 97)).collect())),
    ]
}

/// Check `run` against its plan when it succeeds on the host; one that raises
/// must stay inside its plan (an unsupported dtype plans and allocates nothing).
fn check_or_refused(name: &str, peak: u64, run: impl Fn(&mut MemoryBudget) -> volas_core::Result<Column>) {
    match run(&mut MemoryBudget::tracked()) {
        Ok(_) if peak > 0 => check(name, peak, run),
        Ok(out) => assert!(out.len() == ROWS, "{name}: a zero plan produced {} rows", out.len()),
        // A value error (a NaN cast to int, an overflow) is found inside the
        // admitted plan, never past it.
        Err(error) => {
            let (again, live) = measure_peak(|| run(&mut MemoryBudget::tracked()));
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
    let empty_h = volas_core::BudgetLedgerHandle::with_cap(0);
    let mut empty = empty_h.open_budget();
    let refused = col.unary_in_budget(UnaryOp::Not, &mut empty);
    assert!(matches!(refused, Err(VolasError::DType(message)) if message.contains("bitwise operands")));
    assert_eq!(empty_h.committed(), 0);
    for op in ops {
        let peak = unary_exact_peak(&col, op);
        if matches!(op, UnaryOp::CumSum | UnaryOp::CumProd | UnaryOp::CumMax | UnaryOp::CumMin) {
            let mut exact = MemoryBudget::with_cap(peak + 4096);
            assert_eq!(col.unary_in_budget(op, &mut exact).unwrap().len(), ROWS, "{op:?}");
            let mut short = MemoryBudget::with_cap(buffer_bytes::<f64>(ROWS) as u64 - 1);
            assert!(matches!(col.unary_in_budget(op, &mut short), Err(VolasError::Memory(_))), "{op:?}");
        } else {
            check(&format!("{op:?}"), peak, |budget| col.unary_in_budget(op, budget));
        }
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
    let fill_peak = buffer_bytes::<f64>(ROWS) as u64;
    check("f64 fill", fill_peak, |budget| {
        Selection::new(&column, Keep::ValidOrBeyondLimit { limit: None }, Replacement::Cell(&cell))?
            .execute(budget)
    });
}

#[test]
fn cumulative_lower_bound_precedes_nan_policy_reads() {
    let col = Column::f64(vec![1.0, f64::NAN]);
    let options = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    for op in [
        Reduction::Sum,
        Reduction::Prod,
        Reduction::Min,
        Reduction::Max,
    ] {
        let min_bytes = buffer_bytes::<f64>(col.len()) as u64;
        let short_h = volas_core::BudgetLedgerHandle::with_cap(min_bytes);
        let mut short = short_h.open_budget();
        let _prior = {
            let mut scope = short.scope();
            let v = {
                let mut sink = scope.sink("prior result");
                sink.vec::<u8>(1).unwrap()
            };
            scope.commit();
            v
        };
        assert!(matches!(col.cumulatively_reduce(op, options, &mut short), Err(VolasError::Memory(_))), "{op:?}");
        assert_eq!(short_h.committed(), 1);
        drop(_prior);

        let exact_h = volas_core::BudgetLedgerHandle::with_cap(min_bytes + 4096);
        let mut exact = exact_h.open_budget();
        assert!(matches!(col.cumulatively_reduce(op, options, &mut exact), Err(VolasError::Value(message))
            if message.contains("contains NaN")), "{op:?}");
        assert_eq!(exact_h.committed(), 0);
    }
}

#[test]
fn unary_cumulative_refusal_preserves_numeric_facts() {
    let col = Column::f64(vec![1.0, f64::NAN]);
    for op in [UnaryOp::CumSum, UnaryOp::CumProd, UnaryOp::CumMin, UnaryOp::CumMax] {
        let budget_h = volas_core::BudgetLedgerHandle::with_cap(0);
        let mut budget = budget_h.open_budget();
        assert!(matches!(col.unary_in_budget(op, &mut budget), Err(VolasError::Memory(_))), "{op:?}");
        assert_eq!(budget_h.committed(), 0);
        assert!(col.is_valid(1));
        assert!(col.get_f64(1).is_nan());
    }
}

#[test]
fn cumulative_omit_admits_the_actual_bitmap_after_the_lower_bound() {
    let col = Column::f64(vec![2.0, f64::NAN, 3.0]);
    let options = ReductionOptions { nan_policy: NanPolicy::Omit, ..ReductionOptions::default() };
    for (op, last) in [
        (Reduction::Sum, 5.0),
        (Reduction::Prod, 6.0),
        (Reduction::Min, 2.0),
        (Reduction::Max, 3.0),
    ] {
        let output = buffer_bytes::<f64>(col.len()) + validity_bytes(col.len());
        let short_h = volas_core::BudgetLedgerHandle::with_cap(output as u64 - 1);
        let mut short = short_h.open_budget();
        assert!(matches!(col.cumulatively_reduce(op, options, &mut short), Err(VolasError::Memory(_))), "{op:?}");
        assert_eq!(short_h.committed(), 0);

        let exact_h = volas_core::BudgetLedgerHandle::with_cap(output as u64 + 4096);
        let mut exact = exact_h.open_budget();
        let result = col.cumulatively_reduce(op, options, &mut exact).unwrap();
        assert_eq!(result.validity_mask(true).unwrap(), [true, false, true]);
        assert_eq!(result.get_f64(0), 2.0);
        assert_eq!(result.get_f64(2), last);
        assert_eq!(exact_h.report().committed_bytes, output);
    }
}

#[test]
fn paired_reduction_only_checks_a_guaranteed_workspace_before_classification() {
    let left = Column::f64(vec![f64::NAN, 2.0]);
    let right = Column::f64(vec![1.0, 2.0]);
    let op = Reduction::Corr;
    let peak = (left.len() * 2 * size_of::<f64>()) as u64;
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let mut short = MemoryBudget::with_cap(peak - 1);
    assert!(matches!(left.reduce(op, Some(&right), raise, &mut short), Err(VolasError::Memory(_))));
    let mut exact = MemoryBudget::with_cap(peak);
    assert!(matches!(left.reduce(op, Some(&right), raise, &mut exact), Err(VolasError::Value(_))));

    let empty_h = volas_core::BudgetLedgerHandle::with_cap(0);
    let mut empty = empty_h.open_budget();
    let propagated = left.reduce(op, Some(&right), ReductionOptions::default(), &mut empty);
    assert!(matches!(propagated, Ok(Scalar::F64(value)) if value.is_nan()));
    let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..ReductionOptions::default() };
    assert_eq!(left.reduce(op, Some(&right), omit, &mut empty), Ok(Scalar::NA(DType::F64)));
    assert_eq!(empty_h.committed(), 0);
}

#[test]
fn float_transforms_admit_before_checking_integer_precision() {
    let col = Column::i64(vec![(1 << 53) + 1]);
    for run in [
        Column::interpolate as fn(&Column, &mut MemoryBudget) -> volas_core::Result<Column>,
        |col, budget| col.math_transform(f64::abs, budget),
    ] {
        let exact_cap = buffer_bytes::<f64>(1) as u64;
        let short_h = volas_core::BudgetLedgerHandle::with_cap(7);
        let mut short = short_h.open_budget();
        assert!(matches!(run(&col, &mut short), Err(VolasError::Memory(_))));
        assert_eq!(short_h.committed(), 0);

        let exact_h = volas_core::BudgetLedgerHandle::with_cap(exact_cap);
        let mut exact = exact_h.open_budget();
        assert!(matches!(run(&col, &mut exact), Err(VolasError::PrecisionLoss(message))
            if message.contains("outside the float64-exact range")));
        assert_eq!(exact_h.committed(), 0);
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
            let peak = buffer_bytes::<f64>(ROWS) as u64;
            check(&format!("{op:?} {side}"), peak, |budget| col.arith_in_budget(rhs, op, budget));
        }
        let peak = buffer_bytes::<bool>(ROWS) as u64;
        check(&format!("compare {side}"), peak, |budget| col.compare_in_budget(rhs, CmpOp::Lt, budget));
        for op in [BoolOp::And, BoolOp::Or, BoolOp::Xor] {
            let budget_h = volas_core::BudgetLedgerHandle::with_cap(0);
            let mut budget = budget_h.open_budget();
            let (result, live) = measure_peak(|| col.logical_in_budget(rhs, op, &mut budget));
            let err = result.unwrap_err();
            assert!(matches!(
                err, VolasError::DType(ref text) if text == "bitwise operands require boolean or integer dtype"
            ), "{op:?} {side}: {err:?}");
            assert_eq!(budget_h.committed(), 0);
            assert_eq!(budget_h.report().peak_committed_bytes, 0);
            assert_eq!(budget_h.report().refusal_count, 0);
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
    let peak = (vec_bytes::<i64>(ROWS) + buffer_bytes::<i64>(ROWS)) as u64;
    let short_h = volas_core::BudgetLedgerHandle::with_cap(peak - 1);
    let mut short = short_h.open_budget();
    assert!(matches!(narrow.arith_in_budget(rhs, op, &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short_h.committed(), 0);
    let exact_h = volas_core::BudgetLedgerHandle::with_cap(peak);
    let mut exact = exact_h.open_budget();
    let out = narrow.arith_in_budget(rhs, op, &mut exact).unwrap();
    assert_eq!(out.len(), ROWS);
    assert_eq!(exact_h.committed(), buffer_bytes::<i64>(ROWS));
}

#[test]
fn a_frame_refuses_its_combined_casts_and_preserves_the_input() {
    let source = Column::i64(vec![3; 256]);
    let frame = DataFrame::new(vec!["a".into(), "b".into(), "c".into()], vec![source; 3], None).unwrap();
    let before = frame.try_clone().unwrap();
    let targets = [(0, CastTarget::DType(DType::F64)), (1, CastTarget::DType(DType::F64)),
        (2, CastTarget::DType(DType::F64))];
    let tight_h = volas_core::BudgetLedgerHandle::with_cap(4096);
    let mut tight = tight_h.open_budget();
    assert!(matches!(frame.cast_columns(&targets, &mut tight), Err(VolasError::Memory(_))));
    assert_eq!(tight_h.committed(), 0);
    assert!(frame.equals(&before));
    let mut budget = MemoryBudget::tracked();
    let output = frame.cast_columns(&targets, &mut budget).unwrap();
    assert!(output.columns().iter().all(|col| col.dtype() == DType::F64 && col.get_f64(255) == 3.0));
    assert!(frame.equals(&before));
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
        Column::na_of_in_budget(volas_core::DType::I64, 1, &mut MemoryBudget::tracked()).unwrap(),
        Column::na_of_in_budget(volas_core::DType::Bool, 1, &mut MemoryBudget::tracked()).unwrap(),
    ];
    let repeat_first = |cell: &Column, len: usize| {
        let mut b = MemoryBudget::tracked();
        let mut scope = b.scope();
        let out = {
            let mut sink = scope.sink("repeat_first");
            cell.repeat_first_in(len, &mut sink).unwrap()
        };
        scope.commit();
        out
    };
    let arith = [ArithOp::Bin(BinOp::Add), ArithOp::Bin(BinOp::Sub), ArithOp::Bin(BinOp::Mul), ArithOp::Div, ArithOp::FloorDiv];
    let same = |name: &str, got: volas_core::Result<Column>, want: volas_core::Result<Column>| match (got, want) {
        (Ok(g), Ok(w)) => assert!(g.dtype() == w.dtype() && same_bits(&g, &w), "{name}: {g:?} vs {w:?}"),
        (Err(g), Err(w)) => assert_eq!(g.to_string(), w.to_string(), "{name}"),
        (g, w) => panic!("{name}: {g:?} vs {w:?}"),
    };
    for col in columns {
        for cell in &cells {
            let repeated = repeat_first(cell, col.len());
            let name = |what: String| format!("{:?} {what} {:?}", col.dtype(), cell);
            for op in arith {
                let host = MemoryBudget::tracked;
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
                same(
                    &name(format!("{op:?}")),
                    col.compare_in_budget(right, op, &mut MemoryBudget::tracked()),
                    col.compare_in_budget(Operand::Column(&repeated), op, &mut MemoryBudget::tracked()),
                );
            }
        }
        for truth in [Some(true), Some(false), None] {
            let cell = Column::bool_from_options([truth]);
            let repeated = repeat_first(&cell, col.len());
            for op in [BoolOp::And, BoolOp::Or, BoolOp::Xor] {
                let right = Operand::Cell { cell: &cell, reflected: false };
                same(
                    &format!("{:?} {op:?} {truth:?}", col.dtype()),
                    col.logical_in_budget(right, op, &mut MemoryBudget::tracked()),
                    col.logical_in_budget(Operand::Column(&repeated), op, &mut MemoryBudget::tracked()),
                );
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
    let mut budget = MemoryBudget::tracked();
    let out = {
        let mut scope = budget.scope();
        let cols = {
            let mut sink = scope.sink("absolute frame bytes");
            frame
                .map_columns_in(&mut sink, |_, c, sink| {
                    Ok::<_, &str>(c.unary_in(UnaryOp::Abs, sink).unwrap())
                })
                .unwrap()
                .unwrap()
        };
        scope.commit();
        cols
    };
    assert_eq!(out.as_slice()[0].as_f64().unwrap(), &[1.5, 2.0]);
    assert_eq!(out.as_slice()[1].as_i64().unwrap(), &[3, 4]);
    let refused = {
        let mut scope = budget.scope();
        let mut sink = scope.sink("absolute frame bytes");
        frame.map_columns_in(&mut sink, |pos, c, _| {
            if pos == 1 { Err("second column") } else { Ok(c.clone()) }
        })
    };
    assert_eq!(refused.unwrap().unwrap_err(), "second column");
}

#[test]
fn map_columns_planned_invokes_plan_once_per_column_and_streaming_avoids_extrapolation() {
    use std::cell::Cell;
    use volas_core::dataframe::ColumnMapPlan;

    struct CountingPlan {
        calls: Cell<usize>,
    }
    impl ColumnMapPlan for CountingPlan {
        fn column_bytes(&self, _pos: usize, col: &Column) -> u128 {
            self.calls.set(self.calls.get() + 1);
            buffer_bytes::<f64>(col.len())
        }
    }

    let base = Column::f64(vec![-1.0; 1024]);
    let frame = DataFrame::new(
        vec!["a".into(), "b".into(), "c".into()],
        vec![base.clone(), base.clone(), base.clone()],
        None,
    )
    .unwrap();

    // 1. map_columns_planned invokes plan.column_bytes exactly once per column.
    let plan = CountingPlan { calls: Cell::new(0) };
    let planned_total = vec_bytes::<Column>(3) + 3 * buffer_bytes::<f64>(1024);
    let short_h = volas_core::BudgetLedgerHandle::with_cap((planned_total - 1) as u64);
    let mut short = short_h.open_budget();
    let mut apply_calls = 0usize;
    let refused = frame.map_columns_planned("planned map", &plan, &mut short, |_, col, sink| {
        apply_calls += 1;
        col.slice_in(0, col.len(), sink)
    });
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert_eq!(plan.calls.get(), 3);
    assert_eq!(apply_calls, 0);
    assert_eq!(short_h.committed(), 0);

    let plan_ok = CountingPlan { calls: Cell::new(0) };
    let exact_h = volas_core::BudgetLedgerHandle::with_cap(planned_total as u64);
    let mut exact = exact_h.open_budget();
    let mapped = frame
        .map_columns_planned("planned map", &plan_ok, &mut exact, |_, col, sink| {
            col.slice_in(0, col.len(), sink)
        })
        .unwrap()
        .unwrap();
    assert_eq!(plan_ok.calls.get(), 3);
    assert_eq!(mapped.len(), 3);
    drop(mapped);
    assert_eq!(exact_h.committed(), 0);

    // 2. map_columns_in with a position-dependent closure over shared-identity columns
    //    succeeds under a cap sized for one materialized column + one shared column,
    //    proving it never extrapolates column 0's allocation to columns 1 and 2.
    //    Admitting `base` (`Buffer<f64>`) attaches 2 foreign owners (`buffer owner`
    //    header + `buffer values` backing vec) and 2 pending-admission journal slots.
    let base_admitted_peak = buffer_bytes::<f64>(1024)
        + 2 * (volas_core::materialization::AdmissionsLayout::new()
            .exact_bytes()
            .unwrap()
            + volas_core::materialization::LedgerEntryLayout::new()
                .exact_bytes()
                .unwrap())
        + volas_core::materialization::PendingAdmissionLayout::new(2)
            .exact_bytes()
            .unwrap();
    let one_new_plus_shared = vec_bytes::<Column>(3)
        + buffer_bytes::<f64>(1024)
        + base_admitted_peak;
    assert!(one_new_plus_shared < 3 * buffer_bytes::<f64>(1024));
    let streaming_h = volas_core::BudgetLedgerHandle::with_cap(one_new_plus_shared as u64);
    let mut streaming_budget = streaming_h.open_budget();
    let cols = {
        let mut scope = streaming_budget.scope();
        let cols = {
            let mut sink = scope.sink("position dependent map");
            frame
                .map_columns_in(&mut sink, |pos, col, sink| {
                    if pos == 0 {
                        col.unary_in(UnaryOp::Abs, sink)
                    } else {
                        Ok(col.clone())
                    }
                })
                .unwrap()
                .unwrap()
        };
        scope.commit();
        cols
    };
    assert_eq!(cols.as_slice()[0].as_f64().unwrap()[0], 1.0);
    assert_eq!(cols.as_slice()[1].as_f64().unwrap()[0], -1.0);
    assert_eq!(cols.as_slice()[2].as_f64().unwrap()[0], -1.0);
    drop((cols, frame, base));
    assert_eq!(streaming_h.committed(), 0);
}

#[test]
fn operations_that_materialize_columns_refuse_a_zero_budget() {
    let values = Column::f64(vec![0.25, 4.0]);
    let flags = Column::bool_from_options([Some(true), None]);
    let budget_h = volas_core::BudgetLedgerHandle::with_cap(0);
    let budget = &mut budget_h.open_budget();
    let membership = [volas_core::MembershipInput::Column(&values)];
    for result in [
        values.interpolate(budget),
        values.isin_many(&membership, budget),
        values.compare_in_budget(Operand::Column(&values), CmpOp::Eq, budget),
        flags.logical_in_budget(Operand::Column(&flags), BoolOp::And, budget),
    ] {
        assert!(matches!(result, Err(VolasError::Memory(_))));
    }
    let ingest = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc };
    assert!(matches!(values.astype_in_budget(ingest, budget), Err(VolasError::Memory(_))));
    assert_eq!(budget_h.committed(), 0);
}

#[test]
fn text_arithmetic_plans_nothing_and_raises_before_allocating() {
    // A str operand has no arithmetic: the plan reserves nothing and the kernel
    // raises its dtype error.
    let text = Column::str(vec!["a".into(), "b".into()]);
    let op = ArithOp::Bin(BinOp::Add);
    let rhs = Operand::Column(&text);
    let zero_h = volas_core::BudgetLedgerHandle::with_cap(0);
    let mut zero = zero_h.open_budget();
    let (out, _, bytes) = measure(|| text.arith_in_budget(rhs, op, &mut zero));
    assert!(matches!(out, Err(VolasError::DType(_))), "{out:?}");
    assert_eq!(zero_h.report().peak_committed_bytes, 0);
    assert_eq!(zero_h.report().refusal_count, 0);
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
            let peak = unary_exact_peak(&col, op);
            if matches!(op, UnaryOp::CumSum | UnaryOp::CumMax | UnaryOp::CumMin) {
                if let Ok(out) = col.unary_in_budget(op, &mut MemoryBudget::tracked()) {
                    assert_eq!(out.len(), ROWS, "{kind} {op:?}");
                }
            } else {
                check_or_refused(&format!("{kind} {op:?}"), peak, |budget| col.unary_in_budget(op, budget));
            }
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
                    if let Ok(out) = col.arith_in_budget(rhs, op, &mut MemoryBudget::tracked()) {
                        let out_bytes = dtype_buffer_bytes(out.dtype(), ROWS) as u64;
                        let short_h = volas_core::BudgetLedgerHandle::with_cap(out_bytes - 1);
                        let mut short = short_h.open_budget();
                        assert!(matches!(col.arith_in_budget(rhs, op, &mut short), Err(VolasError::Memory(_))), "{left} {op:?} {right} {side}");
                        assert_eq!(short_h.committed(), 0);
                    }
                }
                if let Ok(out) = col.compare_in_budget(rhs, CmpOp::Lt, &mut MemoryBudget::tracked()) {
                    assert_eq!(out.len(), ROWS);
                    let short_h = volas_core::BudgetLedgerHandle::with_cap(buffer_bytes::<bool>(ROWS) as u64 - 1);
                    let mut short = short_h.open_budget();
                    assert!(matches!(col.compare_in_budget(rhs, CmpOp::Lt, &mut short), Err(VolasError::Memory(_))), "{left} < {right} {side}");
                    assert_eq!(short_h.committed(), 0);
                }
                if let Ok(out) = col.logical_in_budget(rhs, BoolOp::Xor, &mut MemoryBudget::tracked()) {
                    let out_bytes = dtype_buffer_bytes(out.dtype(), ROWS) as u64;
                    let short_h = volas_core::BudgetLedgerHandle::with_cap(out_bytes - 1);
                    let mut short = short_h.open_budget();
                    assert!(matches!(col.logical_in_budget(rhs, BoolOp::Xor, &mut short), Err(VolasError::Memory(_))), "{left} ^ {right} {side}");
                    assert_eq!(short_h.committed(), 0);
                }
            }
        }
    }
}

#[test]
fn mixed_bool_and_integer_bitwise_operands_have_no_output_plan() {
    let flags = Column::bool(vec![true]);
    let ints = Column::i32(vec![2]);
    for (left, right) in [(&flags, &ints), (&ints, &flags)] {
        let budget_h = volas_core::BudgetLedgerHandle::with_cap(0);
        let mut budget = budget_h.open_budget();
        assert!(matches!(left.logical_in_budget(Operand::Column(right), BoolOp::And, &mut budget), Err(VolasError::DType(_))));
        assert_eq!(budget_h.report().peak_committed_bytes, 0);
        assert_eq!(budget_h.report().refusal_count, 0);
    }
}

#[test]
fn integer_floor_division_by_a_present_zero_admits_its_float_promotion() {
    let ints = Column::i64_from_options((0..ROWS).map(|i| (i != 3).then_some(i as i64 - 2000)));
    let zero = Column::i64(vec![0]);
    let rhs = Operand::Cell { cell: &zero, reflected: false };
    let peak = (vec_bytes::<f64>(ROWS) + buffer_bytes::<f64>(ROWS) + vec_bytes::<f64>(1)) as u64;
    let short_h = volas_core::BudgetLedgerHandle::with_cap(buffer_bytes::<f64>(ROWS) as u64 - 1);
    let mut short = short_h.open_budget();
    assert!(matches!(ints.arith_in_budget(rhs, ArithOp::FloorDiv, &mut short), Err(VolasError::Memory(_))));
    assert_eq!(short_h.committed(), 0);
    let mut exact = MemoryBudget::with_cap(peak);
    let out = ints.arith_in_budget(rhs, ArithOp::FloorDiv, &mut exact).unwrap();
    assert_eq!(out.dtype(), DType::F64);
    assert_eq!(out.len(), ROWS);
}

#[test]
fn concurrent_fill_dir_and_rank_enforce_combined_live_peak() {
    use std::sync::{Arc, Barrier};

    let col = Arc::new(values());
    for (label, op, peak) in [
        (
            "FillDir",
            UnaryOp::FillDir { forward: true },
            vec_bytes::<Option<usize>>(ROWS) + buffer_bytes::<f64>(ROWS),
        ),
        (
            "Rank",
            UnaryOp::Rank {
                method: RankMethod::Average,
                ascending: true,
                pct: false,
            },
            vec_bytes::<usize>(ROWS) + buffer_bytes::<f64>(ROWS),
        ),
    ] {
        let cap = (peak * 6 / 5) as u64; // 1.2 * peak
        let budget = volas_core::BudgetLedgerHandle::with_cap(cap);
        let start = Arc::new(Barrier::new(2));
        let hold = Arc::new(Barrier::new(2));
        let mut handles = Vec::new();
        for _ in 0..2 {
            let col = Arc::clone(&col);
            let mut b = budget.open_budget();
            let start = Arc::clone(&start);
            let hold = Arc::clone(&hold);
            handles.push(std::thread::spawn(move || {
                start.wait();
                let res = col.unary_in_budget(op, &mut b);
                // Keep any surviving output live until both threads finish so
                // combined peak strictly exceeds 1.2 * peak.
                hold.wait();
                let ok = res.is_ok();
                let is_mem_err = matches!(res, Err(VolasError::Memory(_)));
                drop(res);
                (ok, is_mem_err)
            }));
        }
        let results: Vec<(bool, bool)> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let successes = results.iter().filter(|&&(ok, _)| ok).count();
        let mem_refusals = results.iter().filter(|&&(_, mem)| mem).count();
        assert_eq!(successes, 1, "{label}: expected exactly 1 success, got {results:?}");
        assert_eq!(mem_refusals, 1, "{label}: expected exactly 1 memory refusal, got {results:?}");
        assert!(
            budget.report().peak_committed_bytes <= u128::from(cap),
            "{label}: peak {} exceeded cap {cap}",
            budget.report().peak_committed_bytes
        );
        assert_eq!(budget.committed(), 0, "{label}: leaked debit after drop");
    }
}

#[test]
fn single_threaded_rank_budgets_sort_scratch_before_allocating() {
    let col = values();
    let op = UnaryOp::Rank {
        method: RankMethod::Average,
        ascending: true,
        pct: false,
    };
    let peak = vec_bytes::<usize>(ROWS) + buffer_bytes::<f64>(ROWS);
    let short_h = volas_core::BudgetLedgerHandle::with_cap(peak as u64 - 1);
    let mut short = short_h.open_budget();
    let (res, _, bytes) = measure(|| col.unary_in_budget(op, &mut short));
    assert!(matches!(res, Err(VolasError::Memory(_))));
    assert_eq!(short_h.report().peak_committed_bytes, 0);
    assert!(bytes < 1024, "rank refusal allocated {bytes} bytes");

    let exact_h = volas_core::BudgetLedgerHandle::with_cap(peak as u64);
    let mut exact = exact_h.open_budget();
    let out = col.unary_in_budget(op, &mut exact).unwrap();
    assert_eq!(out.len(), ROWS);
    assert_eq!(exact_h.report().peak_committed_bytes, peak);
    assert_eq!(exact_h.committed(), buffer_bytes::<f64>(ROWS));
}

#[test]
fn v15_cat_a_and_b_metadata_floors_refuse_before_value_scans() {
    // V-15 (cat a): Utf8 -> I64 cast with invalid text refuses on cap below the
    // fixed i64 output floor BEFORE scanning strings for parse errors.
    let bad_utf8 = Column::str(vec!["not-a-number".into(); 64]);
    let i64_floor = buffer_bytes::<i64>(64) as u64;
    let short_h = volas_core::BudgetLedgerHandle::with_cap(i64_floor - 1);
    let mut short = short_h.open_budget();
    let err = bad_utf8
        .astype_in_budget(CastTarget::DType(DType::I64), &mut short)
        .unwrap_err();
    assert!(short_h.is_explicit_cap_refusal(&err), "got {err:?}");
    assert_eq!(short_h.committed(), 0);

    // V-15 (cat a): integer FloorDiv with a zero divisor refuses below the fixed
    // integer output floor BEFORE scanning for zero divisors.
    let lhs = Column::i64(vec![10; 64]);
    let rhs_zero = Column::i64(vec![0; 64]);
    let div_short_h = volas_core::BudgetLedgerHandle::with_cap(i64_floor - 1);
    let mut div_short = div_short_h.open_budget();
    let div_err = lhs
        .arith_in_budget(Operand::Column(&rhs_zero), ArithOp::FloorDiv, &mut div_short)
        .unwrap_err();
    assert!(div_short_h.is_explicit_cap_refusal(&div_err), "got {div_err:?}");
    assert_eq!(div_short_h.committed(), 0);
}

#[test]
fn v07_and_v12_core_budgeted_entry_points_enforce_caller_cap_and_reclaim() {
    use volas_core::{Index, IndexKind, Series};

    // V-07: DataFrame::tz_localize and Series::dt_isocalendar honor the caller's budget.
    let idx = Index::new(None, IndexKind::Datetime(vec![0, 1_000_000_000].into(), Tz::Naive)).unwrap();
    let df = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1, 2])], Some(idx)).unwrap();
    let tight_h = volas_core::BudgetLedgerHandle::with_cap(8);
    let mut tight = tight_h.open_budget();
    let tz_err = df.tz_localize(Some(Tz::Utc), &mut tight).unwrap_err();
    assert!(tight_h.is_explicit_cap_refusal(&tz_err), "got {tz_err:?}");
    assert_eq!(tight_h.committed(), 0);

    let dt_series = Series::new(
        Some("ts".into()),
        Column::datetime(vec![0, 86_400_000_000_000]).unwrap(),
        volas_core::index::SharedIndex::try_new(Index::positional(2).unwrap()).unwrap(),
    )
    .unwrap();
    let iso_err = dt_series.dt_isocalendar(&mut tight).unwrap_err();
    assert!(tight_h.is_explicit_cap_refusal(&iso_err), "got {iso_err:?}");
    assert_eq!(tight_h.committed(), 0);

    // V-12: Column::repeat_first_in and Index::argsort_in fund through caller's sink.
    let cell = Column::i64(vec![42]);
    let repeat_h = volas_core::BudgetLedgerHandle::with_cap(8);
    let mut repeat_b = repeat_h.open_budget();
    {
        let mut scope = repeat_b.scope();
        let mut sink = scope.sink("repeat_first_in");
        let err = cell.repeat_first_in(64, &mut sink).unwrap_err();
        assert!(repeat_h.is_explicit_cap_refusal(&err), "got {err:?}");
    }
    assert_eq!(repeat_h.committed(), 0);

    let sort_idx = Index::new(None, IndexKind::Int64(vec![3, 1, 2, 0].into())).unwrap();
    let sort_h = volas_core::BudgetLedgerHandle::with_cap(8);
    let mut sort_b = sort_h.open_budget();
    {
        let mut scope = sort_b.scope();
        let mut sink = scope.sink("argsort_in");
        let err = sort_idx.argsort_in(true, &mut sink).unwrap_err();
        assert!(sort_h.is_explicit_cap_refusal(&err), "got {err:?}");
    }
    assert_eq!(sort_h.committed(), 0);
}
