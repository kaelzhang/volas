//! Wave 2 dense capture / contiguous kernel parity and AR-05 `StageState`
//! budget-tracking regression contracts.

use volas_compute::metadata::{
    BollLine, DirectionalLine, GainLossCodec, MaStage, SmoothingCodec, VolatilityCodec,
};
use volas_compute::resume::{
    CaptureRequest, IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorState, IndicatorStep,
};
use volas_compute::window::median;
use volas_compute::IndicatorOptions;
use volas_core::budget::{MemoryBudget, OwnerDescriptor};
use volas_core::{Column, PhysicalRow, Reduction, ReductionOptions, Scalar, VolasError};

fn deterministic_ohlc(len: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_unit = || -> f64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64))
    };
    let (mut high, mut low, mut close) = (Vec::with_capacity(len), Vec::with_capacity(len), Vec::with_capacity(len));
    let mut price = 100.0_f64;
    for i in 0..len {
        let wave = 0.9 * ((i as f64) * 0.08).sin();
        price = (price + wave + (next_unit() - 0.5) * 4.5).clamp(40.0, 220.0);
        let (up, down) = (0.25 + next_unit() * 2.5, 0.25 + next_unit() * 2.5);
        high.push(price + up);
        low.push(price - down);
        close.push(price + (next_unit() - 0.5) * (up + down) * 0.4);
    }
    (high, low, close)
}

fn step_f64(step: IndicatorStep) -> Option<f64> {
    match step {
        IndicatorStep::Value(Scalar::F64(v)) => Some(v),
        IndicatorStep::Value(Scalar::NA(_)) => None,
        other => panic!("unexpected indicator step: {other:?}"),
    }
}

fn col_to_options(col: &Column) -> Vec<Option<f64>> {
    (0..col.len()).map(|row| col.is_valid(row).then(|| col.get_f64(row))).collect()
}

fn assert_opt_bits_eq(got: &[Option<f64>], expected: &[Option<f64>], label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (row, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            g.map(f64::to_bits), e.map(f64::to_bits),
            "{label}: row {row} mismatch (got {g:?}, expected {e:?})"
        );
    }
}

fn state_word_bits(codec: &IndicatorCodec, state: &IndicatorState) -> Vec<u64> {
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(state, &mut words).unwrap();
    words.into_iter().map(f64::to_bits).collect()
}

fn stream_reference(
    codec: &IndicatorCodec,
    cols: &[&Column],
    origin: usize,
    capture_end: usize,
) -> (Vec<Option<f64>>, Vec<u64>) {
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "stream reference").unwrap();
    let mut state = codec.start(origin, &mut res).unwrap();
    let input = IndicatorInput { columns: cols, origin: PhysicalRow(origin) };
    let mut values = Vec::with_capacity(cols[0].len());
    let mut end_bits = Vec::new();
    for row in 0..cols[0].len() {
        values.push(step_f64(codec.step(&mut state, input, PhysicalRow(origin + row), &mut res).unwrap()));
        if row + 1 == capture_end {
            end_bits = state_word_bits(codec, &state);
        }
    }
    (values, end_bits)
}

fn verify_roundtrip_and_continue(
    codec: &IndicatorCodec,
    state: &IndicatorState,
    mark_row: usize,
    full_cols: &[&Column],
    reference: &[Option<f64>],
    continue_rows: usize,
    label: &str,
) {
    assert_eq!(state.next_row(), mark_row, "{label}: unexpected state next_row");
    let budget = MemoryBudget::tracked();
    {
        let mut res = budget.try_reserve(0, "roundtrip checkpoint").unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(state, &mut words).unwrap();
        let cursor = codec
            .inspect_words(words.len(), |i| words[i])
            .unwrap_or_else(|e| panic!("{label}@{mark_row}: inspect_words failed: {e}"));
        assert_eq!(cursor.next_row, mark_row, "{label}@{mark_row}: cursor mismatch");
        let mut restored_words = codec
            .restore(&words, &mut res)
            .unwrap_or_else(|e| panic!("{label}@{mark_row}: restore failed: {e}"));

        let mut encoded = Vec::new();
        codec.encode_state_funded(state, &mut encoded, &mut res).unwrap();
        let mut restored_bytes = codec
            .decode_state(&encoded, &mut res)
            .unwrap_or_else(|e| panic!("{label}@{mark_row}: decode_state failed: {e}"));

        let input = IndicatorInput { columns: full_cols, origin: PhysicalRow(0) };
        let mut got_words = Vec::with_capacity(continue_rows);
        let mut got_bytes = Vec::with_capacity(continue_rows);
        for row in mark_row..mark_row + continue_rows {
            got_words.push(step_f64(codec.step(&mut restored_words, input, PhysicalRow(row), &mut res).unwrap()));
            got_bytes.push(step_f64(codec.step(&mut restored_bytes, input, PhysicalRow(row), &mut res).unwrap()));
        }
        let expected = &reference[mark_row..mark_row + continue_rows];
        assert_opt_bits_eq(&got_words, expected, &format!("{label}@{mark_row} restore+20"));
        assert_opt_bits_eq(&got_bytes, expected, &format!("{label}@{mark_row} decode+20"));
    }
    assert_eq!(budget.report().reserved_bytes, 0, "{label}@{mark_row}: roundtrip leaked bytes");
}

#[derive(Clone, Copy)]
enum OperandKind { Close, HighLow, HighLowClose }

#[allow(clippy::too_many_arguments)]
fn check_capture_case(
    label: &str,
    kernel: IndicatorKernel,
    operands: OperandKind,
    capture_len: usize,
    continue_rows: usize,
    marks: &[PhysicalRow],
    head: [&Column; 3],
    full: [&Column; 3],
) {
    let codec = IndicatorCodec::new(kernel, IndicatorOptions::default()).unwrap();
    let head_slice: &[&Column] = match operands {
        OperandKind::Close => &[head[2]],
        OperandKind::HighLow => &[head[0], head[1]],
        OperandKind::HighLowClose => &[head[0], head[1], head[2]],
    };
    let full_slice: &[&Column] = match operands {
        OperandKind::Close => &[full[2]],
        OperandKind::HighLow => &[full[0], full[1]],
        OperandKind::HighLowClose => &[full[0], full[1], full[2]],
    };
    let (reference, ref_end_bits) = stream_reference(&codec, full_slice, 0, capture_len);

    let budget = MemoryBudget::tracked();
    {
        let mut res = budget.try_reserve(0, "w2 capture").unwrap();
        let captured = codec
            .prepare_capture(CaptureRequest {
                input: IndicatorInput { columns: head_slice, origin: PhysicalRow(0) },
                rows: PhysicalRow(0)..PhysicalRow(capture_len),
                marks,
                initial: None,
            })
            .unwrap()
            .capture(&mut res)
            .unwrap();

        assert_opt_bits_eq(&col_to_options(&captured.values), &reference[..capture_len], label);
        assert_eq!(state_word_bits(&codec, &captured.end), ref_end_bits, "{label}: end words mismatch");
        assert_eq!(captured.marks.len(), marks.len(), "{label}: mark count mismatch");

        for ((mark_row, mark_state), expected_mark) in captured.marks.as_slice().iter().zip(marks) {
            assert_eq!(*mark_row, expected_mark.0, "{label}: mark row mismatch");
            verify_roundtrip_and_continue(&codec, mark_state, *mark_row, full_slice, &reference, continue_rows, label);
        }
        verify_roundtrip_and_continue(
            &codec, &captured.end, capture_len, full_slice, &reference, continue_rows, &format!("{label}[end]"),
        );
    }
    assert_eq!(budget.report().reserved_bytes, 0, "{label}: capture leaked reserved bytes");
}

/// Wave 2 Tier 1 and Tier 2 `CapturePlan::capture` must match row-by-row `step`
/// bit-for-bit, produce valid checkpoints at every mark and end, and roundtrip
/// through `encode` -> `restore` + 20 continuation steps without drift.
#[test]
fn w2_tier1_and_tier2_capture_matches_row_by_row_step_and_roundtrips() {
    const CAPTURE_LEN: usize = 600;
    const CONTINUE_ROWS: usize = 20;
    let (h, l, c) = deterministic_ohlc(CAPTURE_LEN + CONTINUE_ROWS);
    let (h_head, l_head, c_head) = (
        Column::f64(h[..CAPTURE_LEN].to_vec()),
        Column::f64(l[..CAPTURE_LEN].to_vec()),
        Column::f64(c[..CAPTURE_LEN].to_vec()),
    );
    let (h_full, l_full, c_full) = (Column::f64(h), Column::f64(l), Column::f64(c));
    let (head, full) = ([&h_head, &l_head, &c_head], [&h_full, &l_full, &c_full]);
    let marks = &[PhysicalRow(256), PhysicalRow(512), PhysicalRow(599)];
    let trailing_mark = &[PhysicalRow(599)];

    use DirectionalLine as DL;
    use OperandKind as Op;
    let cases: Vec<(&str, IndicatorKernel, OperandKind)> = vec![
        ("ma:20", IndicatorKernel::MovingAverage(MaStage::new(20, 0).unwrap()), Op::Close),
        ("boll.upper:20", IndicatorKernel::Bollinger { period: 20, times: 2.0, line: BollLine::Upper }, Op::Close),
        ("ema:20", IndicatorKernel::Smoothing(SmoothingCodec::ema(20)), Op::Close),
        ("smma:20", IndicatorKernel::Smoothing(SmoothingCodec::wilder(20)), Op::Close),
        ("macd", IndicatorKernel::Macd { fast: 12, slow: 26, signal: Some(9), histogram: true }, Op::Close),
        ("kama:30", IndicatorKernel::MovingAverage(MaStage::new(30, 6).unwrap()), Op::Close),
        ("rsi:14", IndicatorKernel::GainLoss(GainLossCodec::rsi(14)), Op::Close),
        ("cmo:14", IndicatorKernel::GainLoss(GainLossCodec::cmo(14)), Op::Close),
        ("atr:14", IndicatorKernel::Volatility(VolatilityCodec::atr(14)), Op::HighLowClose),
        ("natr:14", IndicatorKernel::Volatility(VolatilityCodec::natr(14)), Op::HighLowClose),
        ("adx:14", IndicatorKernel::Directional { line: DL::Adx, period: 14 }, Op::HighLowClose),
        ("adxr:14", IndicatorKernel::Directional { line: DL::Adxr, period: 14 }, Op::HighLowClose),
        ("plus_di:14", IndicatorKernel::Directional { line: DL::PlusIndicator, period: 14 }, Op::HighLowClose),
        ("minus_di:14", IndicatorKernel::Directional { line: DL::MinusIndicator, period: 14 }, Op::HighLowClose),
        ("dx:14", IndicatorKernel::Directional { line: DL::Dx, period: 14 }, Op::HighLowClose),
        ("plus_dm:14", IndicatorKernel::Directional { line: DL::PlusMovement, period: 14 }, Op::HighLow),
        ("minus_dm:14", IndicatorKernel::Directional { line: DL::MinusMovement, period: 14 }, Op::HighLow),
        ("sar", IndicatorKernel::Sar { acceleration: 0.02, maximum: 0.2 }, Op::HighLow),
    ];

    for (label, kernel, operands) in cases {
        check_capture_case(label, kernel.clone(), operands, CAPTURE_LEN, CONTINUE_ROWS, marks, head, full);
        if label == "ma:20" || label == "boll.upper:20" {
            check_capture_case(
                &format!("{label}[tier1-tail]"), kernel, operands, CAPTURE_LEN, CONTINUE_ROWS, trailing_mark, head, full,
            );
        }
    }
}

/// Wave 2 contiguous batch kernels must match row-by-row streaming bit-for-bit across
/// `atr`, `adx`, `adxr`, `sar`, `rsi`, `cmo`, `boll`, `std`, `var`, `sem`, and `median`.
#[test]
fn w2_contiguous_kernels_match_streaming_bit_for_bit() {
    const LEN: usize = 400;
    let (h_vec, l_vec, c_vec) = deterministic_ohlc(LEN);
    let (h, l, c) = (Column::f64(h_vec), Column::f64(l_vec), Column::f64(c_vec.clone()));

    use DirectionalLine as DL;
    use OperandKind as Op;
    let indicator_cases: Vec<(&str, IndicatorKernel, OperandKind)> = vec![
        ("atr:14", IndicatorKernel::Volatility(VolatilityCodec::atr(14)), Op::HighLowClose),
        ("natr:14", IndicatorKernel::Volatility(VolatilityCodec::natr(14)), Op::HighLowClose),
        ("adx:14", IndicatorKernel::Directional { line: DL::Adx, period: 14 }, Op::HighLowClose),
        ("adxr:14", IndicatorKernel::Directional { line: DL::Adxr, period: 14 }, Op::HighLowClose),
        ("sar", IndicatorKernel::Sar { acceleration: 0.02, maximum: 0.2 }, Op::HighLow),
        ("rsi:14", IndicatorKernel::GainLoss(GainLossCodec::rsi(14)), Op::Close),
        ("cmo:14", IndicatorKernel::GainLoss(GainLossCodec::cmo(14)), Op::Close),
        ("boll.upper:20", IndicatorKernel::Bollinger { period: 20, times: 2.0, line: BollLine::Upper }, Op::Close),
        ("boll.lower:20", IndicatorKernel::Bollinger { period: 20, times: 2.0, line: BollLine::Lower }, Op::Close),
        ("boll.width:20", IndicatorKernel::Bollinger { period: 20, times: 2.0, line: BollLine::Width }, Op::Close),
        ("std:20(ddof=1)", IndicatorKernel::WindowReduction { period: 20, reduction: Reduction::Std { ddof: 1 } }, Op::Close),
        ("var:20(ddof=1)", IndicatorKernel::WindowReduction { period: 20, reduction: Reduction::Var { ddof: 1 } }, Op::Close),
        ("sem:20(ddof=1)", IndicatorKernel::WindowReduction { period: 20, reduction: Reduction::Sem { ddof: 1 } }, Op::Close),
    ];

    for (label, kernel, operands) in indicator_cases {
        let codec = IndicatorCodec::new(kernel, IndicatorOptions::default()).unwrap();
        let cols: &[&Column] = match operands {
            Op::Close => &[&c],
            Op::HighLow => &[&h, &l],
            Op::HighLowClose => &[&h, &l, &c],
        };
        let (streamed, _) = stream_reference(&codec, cols, 0, LEN);
        let mut budget = MemoryBudget::tracked();
        let batch = codec.column(cols, PhysicalRow(0), &mut budget).unwrap();
        assert_opt_bits_eq(&col_to_options(&batch), &streamed, label);
    }

    for window in [20usize, 21usize] {
        let mut budget = MemoryBudget::tracked();
        let got = median(&c, window, window, ReductionOptions::default(), &mut budget).unwrap();
        let expected: Vec<Option<f64>> = (0..LEN)
            .map(|row| {
                if row + 1 < window { return None; }
                let mut slice = c_vec[row + 1 - window..=row].to_vec();
                slice.sort_unstable_by(f64::total_cmp);
                let mid = window / 2;
                Some(if window % 2 == 1 { slice[mid] } else { (slice[mid - 1] + slice[mid]) * 0.5 })
            })
            .collect();
        assert_opt_bits_eq(&col_to_options(&got), &expected, &format!("median:{window}"));
    }
}

/// `AR-05`: `StageState::Smooth` (`Ema`, `T3`) and `StageState::Mama` must be
/// funded on the caller's budget, expose `peak_state_bytes() > 0` and non-empty
/// `collect_owners()`, reject `cap == peak_state_bytes() - 1`, and succeed at
/// `cap == peak_state_bytes()`.
#[test]
fn ar05_stage_state_smooth_and_mama_are_budget_tracked_and_owned() {
    let (_, _, close_vec) = deterministic_ohlc(64);
    let close = Column::f64(close_vec);
    let input = IndicatorInput { columns: &[&close], origin: PhysicalRow(0) };

    let cases: &[(&str, IndicatorKernel)] = &[
        ("Ema(Smoothing)", IndicatorKernel::Smoothing(SmoothingCodec::ema(14))),
        ("Ema(MaStage)", IndicatorKernel::MovingAverage(MaStage::new(14, 1).unwrap())),
        ("T3(MaStage)", IndicatorKernel::MovingAverage(MaStage::new(5, 8).unwrap())),
        ("Mama(MaStage)", IndicatorKernel::MovingAverage(MaStage::new(5, 7).unwrap())),
    ];

    for (label, kernel) in cases {
        let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
        let peak = codec.peak_state_bytes().unwrap();
        assert!(peak > 0, "{label}: expected peak_state_bytes() > 0");
        assert_eq!(codec.peak_state_bytes_for_prefix(64).unwrap(), peak, "{label}: prefix peak mismatch");
        let cap = u64::try_from(peak).expect("stage state peak fits u64");

        let tight = MemoryBudget::with_cap_and_quantum(cap - 1, 1);
        {
            let mut tight_res = tight.try_reserve(0, "ar05 tight").unwrap();
            let err = codec
                .start(0, &mut tight_res)
                .err()
                .unwrap_or_else(|| panic!("{label}: expected Memory refusal at cap = peak - 1"));
            assert!(matches!(err, VolasError::Memory(_)), "{label}: expected Memory, got {err:?}");
        }
        assert_eq!(tight.report().reserved_bytes, 0, "{label}: failed start leaked bytes");

        let exact = MemoryBudget::with_cap_and_quantum(cap, 1);
        {
            let mut exact_res = exact.try_reserve(0, "ar05 exact").unwrap();
            let mut state = codec
                .start(0, &mut exact_res)
                .unwrap_or_else(|e| panic!("{label}: expected admission at exact peak {cap}: {e}"));

            let live_bytes = exact.report().reserved_bytes;
            assert!(live_bytes > 0, "{label}: expected live_bytes > 0");
            assert_eq!(u128::from(live_bytes), peak, "{label}: live bytes != peak_state_bytes()");

            let mut owners: Vec<OwnerDescriptor> = Vec::new();
            state.collect_owners(&mut owners).unwrap();
            assert!(!owners.is_empty(), "{label}: collect_owners() must be non-empty");
            let owned_bytes: u64 = owners.iter().map(|d| d.chargeable_bytes).sum();
            assert_eq!(u128::from(owned_bytes), peak, "{label}: owner bytes != peak_state_bytes()");

            for row in 0..40 {
                codec.step(&mut state, input, PhysicalRow(row), &mut exact_res).unwrap();
            }
            assert_eq!(u128::from(exact.report().reserved_bytes), peak, "{label}: live bytes drifted");
        }
        assert_eq!(exact.report().reserved_bytes, 0, "{label}: drop did not reclaim reserved bytes");
    }
}
