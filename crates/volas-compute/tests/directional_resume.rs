//! Directional indicator (DM/DI/DX/ADX/ADXR) resume parity, zero-divisor guards,
//! and bounded single-window ADXR resume work via IndicatorCodec.

use volas_compute::metadata::DirectionalLine;
use volas_compute::resume::StepOutcome;
use volas_compute::{IndicatorCodec, IndicatorKernel};
use volas_core::materialization::{AllocSink, MemoryBudget};
use volas_core::Column;
use volas_compute::{Clock, IndicatorOptions};

fn budget_with(bytes: u128) -> MemoryBudget {
    u64::try_from(bytes).map_or_else(|_| MemoryBudget::tracked(), MemoryBudget::with_cap)
}

fn ohlc(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut high = Vec::with_capacity(n);
    let mut low = Vec::with_capacity(n);
    let mut close = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64;
        let base = 100.0 + 8.0 * (t * 0.27).sin() + 3.0 * (t * 0.13).cos() + 0.04 * t;
        let h = base + 1.5 + ((i % 5) as f64) * 0.35;
        let l = base - 1.4 - ((i % 4) as f64) * 0.30;
        let c = l + (h - l) * (0.2 + 0.6 * ((i % 7) as f64 / 6.0));
        high.push(h);
        low.push(l);
        close.push(c);
    }
    (high, low, close)
}

fn assert_bits_col(got: &[Option<f64>], want: &Column, from: usize, label: &str) {
    assert_eq!(got.len(), want.len() - from, "{label}: tail len");
    for (idx, &g) in got.iter().enumerate() {
        let row = from + idx;
        let w = want.is_valid(row).then(|| want.get_f64(row));
        match (g, w) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                assert!(
                    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits(),
                    "{label}: mismatch at row {row}: got {a:?} ({:#x}) vs want {b:?} ({:#x})",
                    a.to_bits(),
                    b.to_bits(),
                );
            }
            (a, b) => panic!("{label}: validity mismatch at row {row}: got {a:?} vs want {b:?}"),
        }
    }
}

fn resume_tail(
    codec: &IndicatorCodec,
    inputs: &[&Column],
    from: usize,
    ws: &mut AllocSink<'_, '_>,
) -> Vec<Option<f64>> {
    let head_cols: Vec<Column> = inputs.iter().map(|c| c.slice_in_budget(0, from, &mut MemoryBudget::tracked()).unwrap()).collect();
    let head_refs: Vec<&Column> = head_cols.iter().collect();
    let captured = codec.capture(&head_refs, 0, 0..from, ws).expect("capture");
    let mut words = vec![0.0; captured.word_len()];
    codec
        .write_words(&captured, &mut words)
        .expect("write words");

    let mut budget = MemoryBudget::tracked();
    let mut state = {
        let mut scope = budget.scope();
        let mut sink = scope.sink("indicator checkpoint");
        let state = codec.restore(&words, &mut sink).expect("decode state");
        drop(sink);
        scope.commit();
        state
    };
    let mut out = Vec::with_capacity(inputs[0].len() - from);
    for row in from..inputs[0].len() {
        let row_vals: Vec<Option<f64>> = inputs
            .iter()
            .map(|c| c.is_valid(row).then(|| c.get_f64(row)))
            .collect();
        let StepOutcome::Value(val) = codec
            .advance_row(&mut state, row, &row_vals, Clock::Observations, ws)
            .expect("advance_row")
        else {
            panic!("unexpected rescale decline at row {row}");
        };
        out.push(val);
    }
    out
}

#[test]
fn directional_resume_is_bit_identical_to_full() {
    let (h, l, c) = ohlc(120);
    let high = Column::f64(h);
    let low = Column::f64(l);
    let close = Column::f64(c);
    let p = 14usize;
    let mut ws_budget = budget_with(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut ws = ws_scope.sink("directional resume");
    let options = IndicatorOptions::default();

    let lines = [
        ("plus_dm", DirectionalLine::PlusMovement, true),
        ("minus_dm", DirectionalLine::MinusMovement, true),
        ("plus_di", DirectionalLine::PlusIndicator, false),
        ("minus_di", DirectionalLine::MinusIndicator, false),
        ("dx", DirectionalLine::Dx, false),
        ("adx", DirectionalLine::Adx, false),
        ("adxr", DirectionalLine::Adxr, false),
    ];

    for (name, line, two_input) in lines {
        let codec = IndicatorCodec::new(IndicatorKernel::Directional { line, period: p }, options)
            .expect(name);
        let inputs: Vec<&Column> = if two_input {
            vec![&high, &low]
        } else {
            vec![&high, &low, &close]
        };
        let mut budget = MemoryBudget::tracked();
        let full = codec.column(&inputs, volas_core::PhysicalRow(0), &mut budget).expect(name);
        for &from in &[41usize, 45, 60, 90, 119] {
            let tail = resume_tail(&codec, &inputs, from, &mut ws);
            assert_bits_col(&tail, &full, from, &format!("{name} from={from}"));
        }
    }
    drop(ws);
    ws_scope.commit();
}

#[test]
fn di_dx_zero_divisor_guards() {
    let p = 14usize;
    let from = 20usize;
    let mut ws_budget = budget_with(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut ws = ws_scope.sink("directional resume");
    let options = IndicatorOptions::default();

    // FlatRun series (constant high == low == close): smoothed TR ~ 0 -> 0 on resume.
    let flat = Column::f64(vec![50.0; 40]);
    for (name, line) in [
        ("plus_di", DirectionalLine::PlusIndicator),
        ("minus_di", DirectionalLine::MinusIndicator),
        ("dx", DirectionalLine::Dx),
    ] {
        let codec = IndicatorCodec::new(IndicatorKernel::Directional { line, period: p }, options)
            .expect(name);
        let tail = resume_tail(&codec, &[&flat, &flat, &flat], from, &mut ws);
        assert!(
            tail.iter().all(|&x| x == Some(0.0)),
            "{name} resume flat TR -> 0, got {tail:?}"
        );
    }

    // Strictly shrinking inside bars: +DM == -DM == 0 while TR > 0 -> DX sum guard -> 0.
    let n = 40usize;
    let high_v: Vec<f64> = (0..n).map(|i| 100.0 - i as f64 * 0.5).collect();
    let low_v: Vec<f64> = (0..n).map(|i| 60.0 + i as f64 * 0.5).collect();
    let close_v: Vec<f64> = (0..n).map(|i| 80.0 + (i as f64 * 0.3).sin()).collect();
    for i in 1..n {
        assert!(high_v[i] < high_v[i - 1] && low_v[i] > low_v[i - 1] && high_v[i] > low_v[i]);
    }
    let high = Column::f64(high_v);
    let low = Column::f64(low_v);
    let close = Column::f64(close_v);
    let dx_codec = IndicatorCodec::new(
        IndicatorKernel::Directional {
            line: DirectionalLine::Dx,
            period: p,
        },
        options,
    )
    .expect("dx");
    let tail = resume_tail(&dx_codec, &[&high, &low, &close], from, &mut ws);
    assert!(
        tail.iter().all(|&x| x == Some(0.0)),
        "dx resume zero DI-sum -> 0, got {tail:?}"
    );
    drop(ws);
    ws_scope.commit();
}

#[cfg(volas_test_work)]
#[test]
fn adxr_batch_resume_moves_a_single_window() {
    const W: usize = 32;
    const START: usize = 3 * W;
    const N: usize = START + 2 * W;
    let close_v: Vec<f64> = (1..=N).map(|i| i as f64).collect();
    let close = Column::f64(close_v.clone());
    let seed = close.slice_in_budget(0, START, &mut MemoryBudget::tracked()).unwrap();
    let mut ws_budget = budget_with(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut ws = ws_scope.sink("directional resume");
    let codec = IndicatorCodec::new(
        IndicatorKernel::Directional {
            line: DirectionalLine::Adxr,
            period: W,
        },
        IndicatorOptions::default(),
    )
    .expect("adxr");

    let mut budget = MemoryBudget::tracked();
    let full = codec
        .column(&[&close, &close, &close], volas_core::PhysicalRow(0), &mut budget)
        .expect("full");

    let captured = codec
        .capture(&[&seed, &seed, &seed], 0, 0..START, &mut ws)
        .expect("capture");
    let mut initial = vec![0.0; captured.word_len()];
    codec
        .write_words(&captured, &mut initial)
        .expect("write words");

    let mut state = {
        let mut scope = budget.scope();
        let mut sink = scope.sink("indicator checkpoint");
        let state = codec.restore(&initial, &mut sink).expect("decode");
        drop(sink);
        scope.commit();
        state
    };
    let mut batch = Vec::with_capacity(N - START);
    for (offset, &val) in close_v[START..N].iter().enumerate() {
        let row = START + offset;
        let v = Some(val);
        let StepOutcome::Value(got) = codec
            .advance_row(&mut state, row, &[v, v, v], Clock::Observations, &mut ws)
            .expect("advance_row")
        else {
            panic!("unexpected rescale decline at row {row}");
        };
        batch.push(got);
    }

    // Cross-check every row against a fresh restore + advance_row and full column.
    let mut prev_words = initial;
    for (idx, got) in batch.into_iter().enumerate() {
        let row = START + idx;
        let v = Some(close_v[row]);
        let mut step_state = {
            let mut scope = budget.scope();
            let mut sink = scope.sink("indicator checkpoint");
            let state = codec.restore(&prev_words, &mut sink).expect("decode step");
            drop(sink);
            scope.commit();
            state
        };
        let StepOutcome::Value(expected) = codec
            .advance_row(&mut step_state, row, &[v, v, v], Clock::Observations, &mut ws)
            .expect("advance_row step")
        else {
            panic!("unexpected rescale decline at row {row}");
        };
        assert_eq!(
            got.map(f64::to_bits),
            expected.map(f64::to_bits),
            "row {row}"
        );
        let full_val = full.is_valid(row).then(|| full.get_f64(row));
        assert_eq!(
            got.map(f64::to_bits),
            full_val.map(f64::to_bits),
            "full row {row}"
        );
        let mut next_words = vec![0.0; step_state.word_len()];
        codec
            .write_words(&step_state, &mut next_words)
            .expect("write step");
        prev_words = next_words;
    }
    let mut final_words = vec![0.0; prev_words.len()];
    codec
        .write_words(&state, &mut final_words)
        .expect("write final");
    assert_eq!(
        final_words.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        prev_words.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
    );
    drop(ws);
    ws_scope.commit();
}
