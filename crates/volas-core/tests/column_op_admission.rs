//! Every row-sized `Column` operation reserves its planned output and scratch
//! before allocating: one byte under the plan refuses it before any row-sized
//! buffer exists, the plan itself admits it, and the plan matches the most bytes
//! the operation holds live at once.
#[path = "support/allocation.rs"]
mod allocation;
use allocation::{measure, measure_peak};
use volas_core::budget::try_alloc_exact_vec;
use volas_core::{
    ArithOp, BinOp, BoolOp, CastTarget, ClipBound, CmpOp, Column,
    ColumnView, DType, DataFrame, MemoryBudget, NanPolicy, Operand, RankMethod, Reduction,
    ReductionOptions, Tz, UnaryOp, VolasError,
};

fn buffer_bytes<T: volas_core::Element>(n: usize) -> u128 {
    (n as u128) * (std::mem::size_of::<T>() as u128)
}

fn utf8_buffer_bytes(rows: usize, payload: usize) -> u128 {
    ((rows + 1) as u128) * 8 + (payload as u128)
}

fn validity_bytes(rows: usize) -> u128 {
    (rows.div_ceil(64) as u128) * 8
}

fn vec_bytes<T>(n: usize) -> u128 {
    (n as u128) * (std::mem::size_of::<T>() as u128)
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

/// Returns `(first_alloc_floor, exact_peak)` in bytes for `col.unary_funded(op, &budget)`.
fn unary_exact_bounds(col: &Column, op: UnaryOp) -> (u64, u64) {
    let rows = col.len();
    let dtype = col.dtype();
    let val = if col.has_missing() { validity_bytes(rows) } else { 0 };
    let (floor, peak) = match op {
        UnaryOp::Abs => {
            if dtype == DType::Bool || !dtype.is_numeric() { (0, 0) } else { let b = dtype_buffer_bytes(dtype, rows); (b, b + val) }
        }
        UnaryOp::Neg => {
            if matches!(dtype, DType::F64 | DType::F32 | DType::I64 | DType::I32) {
                let b = dtype_buffer_bytes(dtype, rows); (b, b + val)
            } else { (0, 0) }
        }
        UnaryOp::Not => {
            if matches!(dtype, DType::Bool | DType::I32 | DType::I64) {
                let b = dtype_buffer_bytes(dtype, rows); (b, b + val)
            } else { (0, 0) }
        }
        UnaryOp::Round { .. } => {
            if !dtype.is_numeric() || dtype == DType::Bool { (0, 0) } else { let b = dtype_buffer_bytes(dtype, rows); (b, b + val) }
        }
        UnaryOp::Clip { lower, upper } => {
            let lower_clean = lower.filter(|b| !matches!(b, ClipBound::Float(x) if x.is_nan()));
            let upper_clean = upper.filter(|b| !matches!(b, ClipBound::Float(x) if x.is_nan()));
            match ClipBound::output_dtype(dtype, lower_clean, upper_clean) {
                Some(out) => { let b = dtype_buffer_bytes(out, rows); (b, b + val) }
                None => (0, 0),
            }
        }
        UnaryOp::Diff { n } => {
            if !dtype.is_numeric() && dtype != DType::Bool {
                (0, 0)
            } else {
                let base = dtype_buffer_bytes(dtype, rows);
                let val = if (n < 0 || col.has_missing()) && rows > 0 { validity_bytes(rows) } else { 0 };
                (base, base + val)
            }
        }
        UnaryOp::Shift { n } => {
            let (floor, base) = match col.view() {
                ColumnView::Str(buf, _) => {
                    let payload: usize = (0..rows)
                        .filter_map(|i| {
                            let s = if n >= 0 { i.checked_sub(n.unsigned_abs())? } else { i.checked_add(n.unsigned_abs())? };
                            (s < rows && col.is_valid(s)).then(|| buf.get(s).len())
                        })
                        .sum();
                    (((rows + 1) as u128) * 8, utf8_buffer_bytes(rows, payload))
                }
                _ => { let b = dtype_buffer_bytes(dtype, rows); (b, b) }
            };
            let val = if (n < 0 || col.has_missing()) && rows > 0 { validity_bytes(rows) } else { 0 };
            (floor, base + val)
        }
        UnaryOp::FillDir { forward } => {
            if !col.has_missing() || rows == 0 {
                (0, 0)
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
                let src = vec_bytes::<Option<usize>>(rows);
                (src, src + base)
            }
        }
        UnaryOp::Rank { .. } => {
            let p = vec_bytes::<usize>(rows) + buffer_bytes::<f64>(rows);
            (p, p)
        }
        UnaryOp::NaMask { .. } => { let b = buffer_bytes::<bool>(rows); (b, b) }
        UnaryOp::CumSum | UnaryOp::CumProd | UnaryOp::CumMax | UnaryOp::CumMin => {
            let out_dtype = match (dtype, op) {
                (DType::Bool, UnaryOp::CumSum | UnaryOp::CumProd) => DType::I64,
                _ => dtype,
            };
            let base = dtype_buffer_bytes(out_dtype, rows);
            let val = if col.has_missing() { validity_bytes(rows) } else { 0 };
            (base, base + val)
        }
    };
    (floor as u64, peak as u64)
}

/// The coordinator's plan precision: the most bytes held at once never pass the
/// plan by more than 2.5%, and the plan never passes them by more than 10%.
fn within_plan(peak: u64, live: usize) -> bool {
    let (plan, used) = (peak as f64, live as f64);
    used <= plan * 1.025 && plan <= used * 1.10
}

/// Refused one byte under `floor` before allocating anything row-sized, refused
/// with zero leaked debit one byte under `peak`, and admitted at `peak` with live
/// peak within [`within_plan`].
fn check_bounds(name: &str, floor: u64, peak: u64, run: impl Fn(&MemoryBudget) -> volas_core::Result<Column>) {
    check_bounds_leased(name, floor, peak, 0, run);
}

fn check_bounds_leased(name: &str, floor: u64, peak: u64, leased: u64, run: impl Fn(&MemoryBudget) -> volas_core::Result<Column>) {
    let short_floor = MemoryBudget::with_cap_and_quantum(floor - 1, 1);
    let (refused, _, bytes) = measure(|| run(&short_floor));
    assert!(matches!(refused, Err(VolasError::Memory(ref m)) if m.message.contains("memory budget")),
        "{name}: {:?}", refused.as_ref().map(Column::len));
    assert_eq!(short_floor.report().reserved_bytes, 0, "{name}");
    assert!(bytes < 1024, "{name}: {bytes} bytes allocated before the refusal");
    if peak > floor {
        let short_peak = MemoryBudget::with_cap_and_quantum(peak - 1, 1);
        assert!(matches!(run(&short_peak), Err(VolasError::Memory(_))), "{name}");
        assert_eq!(short_peak.report().reserved_bytes, 0, "{name}");
    }
    let exact = MemoryBudget::with_cap_and_quantum(peak, 1);
    let (out, live) = measure_peak(|| run(&exact));
    assert_eq!(out.unwrap_or_else(|e| panic!("{name}: {e}")).len(), ROWS, "{name}");
    let alloc_peak = peak.saturating_sub(leased);
    assert!(within_plan(alloc_peak, live), "{name}: planned {alloc_peak} bytes (budget {peak}, leased {leased}), live peak {live} ({:.4})", live as f64 / alloc_peak as f64);
}

fn check(name: &str, peak: u64, run: impl Fn(&MemoryBudget) -> volas_core::Result<Column>) {
    check_bounds(name, peak, peak, run);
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
        ("str", {
            let values: Vec<Option<String>> = (0..ROWS).map(|i| present(i).then(|| format!("cell-{}", i % 97))).collect();
            let b = MemoryBudget::tracked();
            let mut r = b.try_reserve(0, "str").unwrap();
            Column::str_from_options_funded(values.iter().map(Option::as_deref), &mut r).unwrap()
        }),
        ("dense str", Column::str((0..ROWS).map(|i| format!("cell-{}", i % 97)).collect())),
    ]
}

/// Check `run` against its plan when it succeeds on the host; one that raises
/// must stay inside its plan (an unsupported dtype plans and allocates nothing).
fn check_or_refused(name: &str, floor: u64, peak: u64, run: impl Fn(&MemoryBudget) -> volas_core::Result<Column>) {
    check_or_refused_leased(name, floor, peak, 0, run);
}

fn check_or_refused_leased(name: &str, floor: u64, peak: u64, leased: u64, run: impl Fn(&MemoryBudget) -> volas_core::Result<Column>) {
    match run(&MemoryBudget::tracked()) {
        Ok(_) if peak > 0 => check_bounds_leased(name, floor, peak, leased, run),
        Ok(out) => assert!(out.len() == ROWS, "{name}: a zero plan produced {} rows", out.len()),
        // A value error (a NaN cast to int, an overflow) is found inside the
        // admitted plan, never past it.
        Err(error) => {
            let (again, live) = measure_peak(|| run(&MemoryBudget::tracked()));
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
    let empty = MemoryBudget::with_cap_and_quantum(0, 1);
    let refused = col.unary_funded(UnaryOp::Not, &empty);
    assert!(matches!(refused, Err(VolasError::DType(message)) if message.contains("bitwise operands")));
    assert_eq!(empty.report().reserved_bytes, 0);
    for op in ops {
        let (floor, peak) = unary_exact_bounds(&col, op);
        if matches!(op, UnaryOp::CumSum | UnaryOp::CumProd | UnaryOp::CumMax | UnaryOp::CumMin) {
            let exact = MemoryBudget::with_cap_and_quantum(peak + 4096, 1);
            assert_eq!(col.unary_funded(op, &exact).unwrap().len(), ROWS, "{op:?}");
            let short = MemoryBudget::with_cap_and_quantum(buffer_bytes::<f64>(ROWS) as u64 - 1, 1);
            assert!(matches!(col.unary_funded(op, &short), Err(VolasError::Memory(_))), "{op:?}");
            assert_eq!(short.report().reserved_bytes, 0, "{op:?}");
        } else {
            check_bounds(&format!("{op:?}"), floor, peak, |budget| col.unary_funded(op, budget));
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
            check_or_refused(&format!("{name} fill {value}"), peak, peak, |budget| selection()?.execute(budget));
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
        let short = MemoryBudget::with_cap_and_quantum(min_bytes, 1);
        let mut prior_res = short.try_reserve(0, "prior result").unwrap();
        let _prior = try_alloc_exact_vec::<u8>(1, &mut prior_res, "prior result").unwrap();
        assert!(matches!(col.cumulatively_reduce_funded(op, options, &short), Err(VolasError::Memory(_))), "{op:?}");
        assert_eq!(short.report().reserved_bytes, 1);
        drop(_prior);
        drop(prior_res);
        assert_eq!(short.report().reserved_bytes, 0);

        let exact = MemoryBudget::with_cap_and_quantum(min_bytes + 4096, 1);
        assert!(matches!(col.cumulatively_reduce_funded(op, options, &exact), Err(VolasError::Value(message))
            if message.contains("contains NaN")), "{op:?}");
        assert_eq!(exact.report().reserved_bytes, 0);
    }
}

#[test]
fn unary_cumulative_refusal_preserves_numeric_facts() {
    let col = Column::f64(vec![1.0, f64::NAN]);
    for op in [UnaryOp::CumSum, UnaryOp::CumProd, UnaryOp::CumMin, UnaryOp::CumMax] {
        let budget = MemoryBudget::with_cap_and_quantum(0, 1);
        assert!(matches!(col.unary_funded(op, &budget), Err(VolasError::Memory(_))), "{op:?}");
        assert_eq!(budget.report().reserved_bytes, 0);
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
        let short = MemoryBudget::with_cap_and_quantum(output as u64 - 1, 1);
        assert!(matches!(col.cumulatively_reduce_funded(op, options, &short), Err(VolasError::Memory(_))), "{op:?}");
        assert_eq!(short.report().reserved_bytes, 0);

        let exact = MemoryBudget::with_cap_and_quantum(output as u64 + 4096, 1);
        let result = col.cumulatively_reduce_funded(op, options, &exact).unwrap();
        assert_eq!(result.validity_mask(true).unwrap(), [true, false, true]);
        assert_eq!(result.get_f64(0), 2.0);
        assert_eq!(result.get_f64(2), last);
        assert_eq!(exact.report().reserved_bytes, output as u64);
    }
}

#[test]
fn paired_reduction_only_checks_a_guaranteed_workspace_before_classification() {
    let left = Column::f64(vec![f64::NAN, 2.0]);
    let right = Column::f64(vec![1.0, 2.0]);
    let df = DataFrame::new(vec!["l".into(), "r".into()], vec![left, right], None).unwrap();
    let op = Reduction::Corr;
    let raise = ReductionOptions { nan_policy: NanPolicy::Raise, ..ReductionOptions::default() };
    let zero = MemoryBudget::with_cap_and_quantum(0, 1);
    assert!(matches!(df.pairwise_funded(op, raise, &zero), Err(VolasError::Memory(_))));
    assert_eq!(zero.report().reserved_bytes, 0);

    let tracked = MemoryBudget::tracked_with_quantum(1);
    assert!(matches!(df.pairwise_funded(op, raise, &tracked), Err(VolasError::Value(_))));
    assert_eq!(tracked.report().reserved_bytes, 0);

    let propagated = df.pairwise_funded(op, ReductionOptions::default(), &tracked).unwrap();
    assert!(propagated.columns()[1].get_f64(0).is_nan());
    let omit = ReductionOptions { nan_policy: NanPolicy::Omit, ..ReductionOptions::default() };
    let omitted = df.pairwise_funded(op, omit, &tracked).unwrap();
    assert!(!omitted.columns()[1].is_valid(0));
    drop((propagated, omitted));
    assert_eq!(tracked.report().reserved_bytes, 0);
}

#[test]
fn float_transforms_admit_before_checking_integer_precision() {
    let col = Column::i64(vec![(1 << 53) + 1]);
    let exact_cap = buffer_bytes::<f64>(1) as u64;
    let short = MemoryBudget::with_cap_and_quantum(exact_cap - 1, 1);
    assert!(matches!(
        col.astype_funded(CastTarget::DType(DType::F64), &short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.report().reserved_bytes, 0);

    let exact = MemoryBudget::with_cap_and_quantum(exact_cap, 1);
    assert!(matches!(
        col.astype_funded(CastTarget::DType(DType::F64), &exact),
        Err(VolasError::PrecisionLoss(message))
            if message.contains("not exactly representable as float64")
                || message.contains("outside the float64-exact range")
    ));
    assert_eq!(exact.report().reserved_bytes, 0);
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
            let floor = validity_bytes(ROWS) as u64;
            let peak = (buffer_bytes::<f64>(ROWS) + validity_bytes(ROWS)) as u64;
            check_bounds(&format!("{op:?} {side}"), floor, peak, |budget| col.arith_funded(rhs, op, budget));
        }
        let cmp_buf = buffer_bytes::<bool>(ROWS) as u64;
        let cmp_peak = (buffer_bytes::<bool>(ROWS) + validity_bytes(ROWS)) as u64;
        let short_cmp = MemoryBudget::with_cap_and_quantum(cmp_buf - 1, 1);
        let (refused, _, bytes) = measure(|| col.compare_funded(rhs, CmpOp::Lt, &short_cmp));
        assert!(matches!(refused, Err(VolasError::Memory(_))), "compare {side}");
        assert_eq!(short_cmp.report().reserved_bytes, 0, "compare {side}");
        assert!(bytes < 1024, "compare {side}: {bytes} bytes allocated before refusal");
        let exact_cmp = MemoryBudget::with_cap_and_quantum(cmp_peak, 1);
        let (out, live) = measure_peak(|| col.compare_funded(rhs, CmpOp::Lt, &exact_cmp));
        assert_eq!(out.unwrap().len(), ROWS, "compare {side}");
        assert!(within_plan(cmp_buf, live), "compare {side}: live {live} vs {cmp_buf}");
        for op in [BoolOp::And, BoolOp::Or, BoolOp::Xor] {
            let budget = MemoryBudget::with_cap_and_quantum(0, 1);
            let (result, live) = measure_peak(|| col.logical_funded(rhs, op, &budget));
            let err = result.unwrap_err();
            assert!(matches!(
                err, VolasError::DType(ref text) if text == "bitwise operands require boolean or integer dtype"
            ), "{op:?} {side}: {err:?}");
            assert_eq!(budget.report().reserved_bytes, 0);
            assert_eq!(budget.report().peak_reserved_bytes, 0);
            assert_eq!(budget.report().refusal_count, 0);
            assert!(live <= 1024, "{op:?} {side}: {live} live bytes");
        }
    }
}

#[test]
fn integer_arithmetic_plans_its_operand_conversions() {
    // int32 + int64 computes in int64, reading the int32 side in place into one i64 output buffer.
    let narrow = Column::i32((0..ROWS as i32).collect());
    let wide = Column::i64((0..ROWS as i64).map(|i| i - 9).collect());
    let op = ArithOp::Bin(BinOp::Add);
    let rhs = Operand::Column(&wide);
    let peak = buffer_bytes::<i64>(ROWS) as u64;
    let short = MemoryBudget::with_cap_and_quantum(peak - 1, 1);
    assert!(matches!(narrow.arith_funded(rhs, op, &short), Err(VolasError::Memory(_))));
    assert_eq!(short.report().reserved_bytes, 0);
    let exact = MemoryBudget::with_cap_and_quantum(peak, 1);
    let out = narrow.arith_funded(rhs, op, &exact).unwrap();
    assert_eq!(out.len(), ROWS);
    assert_eq!(exact.report().reserved_bytes, peak);
}

#[test]
fn a_frame_refuses_its_combined_casts_and_preserves_the_input() {
    let source = Column::i64(vec![3; 256]);
    let frame = DataFrame::new(vec!["a".into(), "b".into(), "c".into()], vec![source; 3], None).unwrap();
    let before = frame.try_clone().unwrap();
    let targets = [(0, CastTarget::DType(DType::F64)), (1, CastTarget::DType(DType::F64)),
        (2, CastTarget::DType(DType::F64))];
    let tight = MemoryBudget::with_cap_and_quantum(4096, 1);
    assert!(matches!(frame.cast_columns_funded(&targets, &tight), Err(VolasError::Memory(_))));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(frame.equals(&before));
    let budget = MemoryBudget::tracked();
    let output = frame.cast_columns_funded(&targets, &budget).unwrap();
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
        Column::na_of_funded(volas_core::DType::I64, 1, &mut MemoryBudget::tracked().try_reserve(0, "na").unwrap()).unwrap(),
        Column::na_of_funded(volas_core::DType::Bool, 1, &mut MemoryBudget::tracked().try_reserve(0, "na").unwrap()).unwrap(),
    ];
    let repeat_first = |cell: &Column, len: usize| {
        let b = MemoryBudget::tracked();
        let mut res = b.try_reserve(0, "repeat_first").unwrap();
        cell.repeat_first_funded(len, &mut res).unwrap()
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
                same(&name(format!("{op:?}")), col.arith_funded(right, op, &host()), col.arith_funded(Operand::Column(&repeated), op, &host()));
                same(&name(format!("reflected {op:?}")), col.arith_funded(left, op, &host()), repeated.arith_funded(Operand::Column(col), op, &host()));
            }
            if !cell.is_valid(0) {
                continue;
            }
            for op in [CmpOp::Eq, CmpOp::Ne, CmpOp::Lt, CmpOp::Le, CmpOp::Gt, CmpOp::Ge] {
                let right = Operand::Cell { cell, reflected: false };
                same(
                    &name(format!("{op:?}")),
                    col.compare_funded(right, op, &MemoryBudget::tracked()),
                    col.compare_funded(Operand::Column(&repeated), op, &MemoryBudget::tracked()),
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
                    col.logical_funded(right, op, &MemoryBudget::tracked()),
                    col.logical_funded(Operand::Column(&repeated), op, &MemoryBudget::tracked()),
                );
            }
        }
    }
}

#[test]
fn a_frame_maps_its_columns_inside_one_admission_and_returns_the_kernel_error() {
    let frame = DataFrame::new(
        vec!["a".into(), "b".into()],
        vec![Column::f64(vec![-1.5, 2.0]), Column::i64(vec![-3, 4])],
        None,
    )
    .unwrap();
    let budget = MemoryBudget::tracked();
    let out = frame
        .map_columns_funded(&budget, |_, c, b| {
            Ok::<_, &str>(c.unary_funded(UnaryOp::Abs, b).unwrap())
        })
        .unwrap()
        .unwrap();
    assert_eq!(out.columns()[0].as_f64().unwrap(), &[1.5, 2.0]);
    assert_eq!(out.columns()[1].as_i64().unwrap(), &[3, 4]);
    let refused = frame.map_columns_funded(&budget, |pos, c, _| {
        if pos == 1 { Err("second column") } else { Ok(c.clone()) }
    });
    assert_eq!(refused.unwrap().unwrap_err(), "second column");
}

#[test]
fn map_columns_planned_invokes_plan_once_per_column_and_streaming_avoids_extrapolation() {
    let base = Column::f64(vec![-1.0; 1024]);
    let frame = DataFrame::new(
        vec!["a".into(), "b".into(), "c".into()],
        vec![base.clone(), base.clone(), base.clone()],
        None,
    )
    .unwrap();

    // 1. map_columns_funded enforces the caller cap across all columns and reclaims on refusal.
    let probe = MemoryBudget::tracked_with_quantum(1);
    let mapped_probe = frame
        .map_columns_funded(&probe, |_, col, b| col.slice_in_ar7_budget(0, col.len(), b))
        .unwrap()
        .unwrap();
    assert_eq!(mapped_probe.width(), 3);
    let exact_peak = probe.report().peak_reserved_bytes;
    drop(mapped_probe);
    assert_eq!(probe.report().reserved_bytes, 0);

    let short = MemoryBudget::with_cap_and_quantum(exact_peak - 1, 1);
    let refused = frame.map_columns_funded(&short, |_, col, b| {
        col.slice_in_ar7_budget(0, col.len(), b)
    });
    assert!(matches!(refused, Err(VolasError::Memory(_)) | Ok(Err(VolasError::Memory(_)))));
    assert_eq!(short.report().reserved_bytes, 0);

    let exact = MemoryBudget::with_cap_and_quantum(exact_peak, 1);
    let mapped = frame
        .map_columns_funded(&exact, |_, col, b| col.slice_in_ar7_budget(0, col.len(), b))
        .unwrap()
        .unwrap();
    assert_eq!(mapped.width(), 3);
    drop(mapped);
    assert_eq!(exact.report().reserved_bytes, 0);

    // 2. A position-dependent closure over shared-identity columns succeeds under a cap
    //    strictly below 3 materialized columns, proving no extrapolation from column 0.
    let one_new_plus_shared = (vec_bytes::<Column>(3) + 2 * buffer_bytes::<f64>(1024) + 1024) as u64;
    assert!(u128::from(one_new_plus_shared) < 3 * buffer_bytes::<f64>(1024));
    let streaming = MemoryBudget::with_cap_and_quantum(one_new_plus_shared, 1);
    let cols = frame
        .map_columns_funded(&streaming, |pos, col, b| {
            if pos == 0 {
                col.unary_funded(UnaryOp::Abs, b)
            } else {
                Ok(col.clone())
            }
        })
        .unwrap()
        .unwrap();
    assert_eq!(cols.columns()[0].as_f64().unwrap()[0], 1.0);
    assert_eq!(cols.columns()[1].as_f64().unwrap()[0], -1.0);
    assert_eq!(cols.columns()[2].as_f64().unwrap()[0], -1.0);
    drop((cols, frame, base));
    assert_eq!(streaming.report().reserved_bytes, 0);
}

#[test]
fn operations_that_materialize_columns_refuse_a_zero_budget() {
    let values = Column::f64(vec![0.25, 4.0]);
    let flags = Column::bool_from_options([Some(true), None]);
    let budget = MemoryBudget::with_cap_and_quantum(0, 1);
    let membership = volas_core::MembershipInput::Column(&values);
    for result in [
        values.interpolate_funded_ar7(None, &budget),
        values.isin_many_funded(membership, &budget),
        values.compare_funded(Operand::Column(&values), CmpOp::Eq, &budget),
        flags.logical_funded(Operand::Column(&flags), BoolOp::And, &budget),
    ] {
        assert!(matches!(result, Err(VolasError::Memory(_))));
    }
    let ingest = CastTarget::Ingest { errors: volas_core::DatetimeParseErrors::Raise, nan_to_na: volas_core::FloatNaNMode::Preserve, unit: volas_core::datetime::EpochUnit::Seconds, format: None, tz: &Tz::Utc };
    assert!(matches!(values.astype_funded(ingest, &budget), Err(VolasError::Memory(_))));
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn text_arithmetic_plans_nothing_and_raises_before_allocating() {
    let text = Column::str(vec!["a".into(), "b".into()]);
    let op = ArithOp::Bin(BinOp::Add);
    let rhs = Operand::Column(&text);
    let zero = MemoryBudget::with_cap_and_quantum(0, 1);
    let (out, _, bytes) = measure(|| text.arith_funded(rhs, op, &zero));
    assert!(matches!(out, Err(VolasError::DType(_))), "{out:?}");
    assert_eq!(zero.report().peak_reserved_bytes, 0);
    assert_eq!(zero.report().refusal_count, 0);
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
            let (floor, peak) = unary_exact_bounds(&col, op);
            if matches!(op, UnaryOp::CumSum | UnaryOp::CumMax | UnaryOp::CumMin) {
                if let Ok(out) = col.unary_funded(op, &MemoryBudget::tracked()) {
                    assert_eq!(out.len(), ROWS, "{kind} {op:?}");
                }
            } else {
                let leased = if col.has_missing()
                    && matches!(op, UnaryOp::Abs | UnaryOp::Neg | UnaryOp::Not | UnaryOp::Round { .. } | UnaryOp::Clip { .. })
                {
                    validity_bytes(col.len()) as u64
                } else {
                    0
                };
                check_or_refused_leased(&format!("{kind} {op:?}"), floor, peak, leased, |budget| col.unary_funded(op, budget));
            }
        }
    }
}

#[test]
fn binary_operations_admit_their_plan_for_every_operand_shape() {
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
                    if let Ok(out) = col.arith_funded(rhs, op, &MemoryBudget::tracked()) {
                        let out_bytes = dtype_buffer_bytes(out.dtype(), ROWS) as u64;
                        let short = MemoryBudget::with_cap_and_quantum(out_bytes - 1, 1);
                        assert!(matches!(col.arith_funded(rhs, op, &short), Err(VolasError::Memory(_))), "{left} {op:?} {right} {side}");
                        assert_eq!(short.report().reserved_bytes, 0);
                    }
                }
                if let Ok(out) = col.compare_funded(rhs, CmpOp::Lt, &MemoryBudget::tracked()) {
                    assert_eq!(out.len(), ROWS);
                    let short = MemoryBudget::with_cap_and_quantum(buffer_bytes::<bool>(ROWS) as u64 - 1, 1);
                    assert!(matches!(col.compare_funded(rhs, CmpOp::Lt, &short), Err(VolasError::Memory(_))), "{left} < {right} {side}");
                    assert_eq!(short.report().reserved_bytes, 0);
                }
                if let Ok(out) = col.logical_funded(rhs, BoolOp::Xor, &MemoryBudget::tracked()) {
                    let out_bytes = dtype_buffer_bytes(out.dtype(), ROWS) as u64;
                    let short = MemoryBudget::with_cap_and_quantum(out_bytes - 1, 1);
                    assert!(matches!(col.logical_funded(rhs, BoolOp::Xor, &short), Err(VolasError::Memory(_))), "{left} ^ {right} {side}");
                    assert_eq!(short.report().reserved_bytes, 0);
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
        let budget = MemoryBudget::with_cap_and_quantum(0, 1);
        assert!(matches!(left.logical_funded(Operand::Column(right), BoolOp::And, &budget), Err(VolasError::DType(_))));
        assert_eq!(budget.report().peak_reserved_bytes, 0);
        assert_eq!(budget.report().refusal_count, 0);
    }
}

#[test]
fn integer_floor_division_by_a_present_zero_admits_its_float_promotion() {
    let ints = Column::i64_from_options((0..ROWS).map(|i| (i != 3).then_some(i as i64 - 2000)));
    let zero = Column::i64(vec![0]);
    let rhs = Operand::Cell { cell: &zero, reflected: false };
    let peak = (buffer_bytes::<f64>(ROWS) + validity_bytes(ROWS)) as u64;
    let short = MemoryBudget::with_cap_and_quantum(buffer_bytes::<f64>(ROWS) as u64 - 1, 1);
    assert!(matches!(ints.arith_funded(rhs, ArithOp::FloorDiv, &short), Err(VolasError::Memory(_))));
    assert_eq!(short.report().reserved_bytes, 0);
    let exact = MemoryBudget::with_cap_and_quantum(peak, 1);
    let out = ints.arith_funded(rhs, ArithOp::FloorDiv, &exact).unwrap();
    assert_eq!(out.dtype(), DType::F64);
    assert_eq!(out.len(), ROWS);
    assert_eq!(exact.report().reserved_bytes, peak);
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
        let budget = MemoryBudget::with_cap_and_quantum(cap, 1);
        let start = Arc::new(Barrier::new(2));
        let hold = Arc::new(Barrier::new(2));
        let mut handles = Vec::new();
        for _ in 0..2 {
            let col = Arc::clone(&col);
            let b = budget.clone();
            let start = Arc::clone(&start);
            let hold = Arc::clone(&hold);
            handles.push(std::thread::spawn(move || {
                start.wait();
                let res = col.unary_funded(op, &b);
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
            budget.report().peak_reserved_bytes <= cap,
            "{label}: peak {} exceeded cap {cap}",
            budget.report().peak_reserved_bytes
        );
        assert_eq!(budget.report().reserved_bytes, 0, "{label}: leaked debit after drop");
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
    let peak = (vec_bytes::<usize>(ROWS) + buffer_bytes::<f64>(ROWS)) as u64;
    let short = MemoryBudget::with_cap_and_quantum(peak - 1, 1);
    let (res, _, bytes) = measure(|| col.unary_funded(op, &short));
    assert!(matches!(res, Err(VolasError::Memory(_))));
    assert_eq!(short.report().peak_reserved_bytes, 0);
    assert!(bytes < 1024, "rank refusal allocated {bytes} bytes");

    let exact = MemoryBudget::with_cap_and_quantum(peak, 1);
    let out = col.unary_funded(op, &exact).unwrap();
    assert_eq!(out.len(), ROWS);
    assert_eq!(exact.report().peak_reserved_bytes, peak);
    assert_eq!(exact.report().reserved_bytes, (buffer_bytes::<f64>(ROWS) + validity_bytes(ROWS)) as u64);
}

#[test]
fn v15_cat_a_and_b_metadata_floors_refuse_before_value_scans() {
    // V-15 (cat a): Utf8 -> I64 cast with invalid text refuses on cap below the
    // fixed i64 output floor BEFORE scanning strings for parse errors.
    let bad_utf8 = Column::str(vec!["not-a-number".into(); 64]);
    let i64_floor = buffer_bytes::<i64>(64) as u64;
    let short = MemoryBudget::with_cap_and_quantum(i64_floor - 1, 1);
    let err = bad_utf8
        .astype_funded(CastTarget::DType(DType::I64), &short)
        .unwrap_err();
    assert!(short.is_explicit_cap_refusal(&err), "got {err:?}");
    assert_eq!(short.report().reserved_bytes, 0);

    // V-15 (cat a): integer FloorDiv with a zero divisor refuses below the fixed
    // integer output floor BEFORE scanning for zero divisors.
    let lhs = Column::i64(vec![10; 64]);
    let rhs_zero = Column::i64(vec![0; 64]);
    let div_short = MemoryBudget::with_cap_and_quantum(i64_floor - 1, 1);
    let div_err = lhs
        .arith_funded(Operand::Column(&rhs_zero), ArithOp::FloorDiv, &div_short)
        .unwrap_err();
    assert!(div_short.is_explicit_cap_refusal(&div_err), "got {div_err:?}");
    assert_eq!(div_short.report().reserved_bytes, 0);
}

#[test]
fn v07_and_v12_core_budgeted_entry_points_enforce_caller_cap_and_reclaim() {
    use volas_core::{Index, IndexKind, Series};

    // V-07: DataFrame::tz_localize_funded and Series::dt_isocalendar_funded honor the caller's budget.
    let idx = Index::new(None, IndexKind::Datetime(vec![0, 1_000_000_000].into(), Tz::Naive)).unwrap();
    let df = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1, 2])], Some(idx)).unwrap();
    let tight = MemoryBudget::with_cap_and_quantum(8, 1);
    let tz_err = df.tz_localize_funded(Some(Tz::Utc), &tight).unwrap_err();
    assert!(tight.is_explicit_cap_refusal(&tz_err), "got {tz_err:?}");
    assert_eq!(tight.report().reserved_bytes, 0);

    let dt_series = Series::new(
        Some("ts".into()),
        Column::datetime(vec![0, 86_400_000_000_000]).unwrap(),
        volas_core::index::SharedIndex::try_new(Index::positional(2).unwrap()).unwrap(),
    )
    .unwrap();
    let iso_err = dt_series.dt_isocalendar_funded(&tight).unwrap_err();
    assert!(tight.is_explicit_cap_refusal(&iso_err), "got {iso_err:?}");
    assert_eq!(tight.report().reserved_bytes, 0);

    // V-12: Column::repeat_first_funded and Index::argsort_funded fund through caller's reservation.
    let cell = Column::i64(vec![42]);
    let repeat_b = MemoryBudget::with_cap_and_quantum(8, 1);
    {
        let mut res = repeat_b.try_reserve(0, "repeat_first_funded").unwrap();
        let err = cell.repeat_first_funded(64, &mut res).unwrap_err();
        assert!(repeat_b.is_explicit_cap_refusal(&err), "got {err:?}");
    }
    assert_eq!(repeat_b.report().reserved_bytes, 0);

    let sort_idx = Index::new(None, IndexKind::Int64(vec![3, 1, 2, 0].into())).unwrap();
    let sort_b = MemoryBudget::with_cap_and_quantum(8, 1);
    {
        let mut res = sort_b.try_reserve(0, "argsort_funded").unwrap();
        let err = sort_idx.argsort_funded(true, &mut res).unwrap_err();
        assert!(sort_b.is_explicit_cap_refusal(&err), "got {err:?}");
    }
    assert_eq!(sort_b.report().reserved_bytes, 0);
}
