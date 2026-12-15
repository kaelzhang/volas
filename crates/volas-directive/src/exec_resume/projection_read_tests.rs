use crate::exec::execute;
use crate::exec_resume::{execute_with_states};
use crate::session_fixtures::capture;
use crate::frame_runtime::{advance_cached_in_budget, PreparedCache};
use crate::live::LiveFrame;
use crate::{parse, Ast};
use volas_core::{Column, DataFrame, MemoryBudget, Scalar};
use volas_numeric::exact::work::measure_projection_reads;

const NAME: &str = "signal";

fn prices(values: &[f64]) -> DataFrame {
    DataFrame::new(
        vec!["close".into()],
        vec![Column::f64(values.to_vec())],
        None,
    )
    .unwrap()
}

fn assert_values(column: &Column, expected: &[f64]) {
    assert_eq!(column.len(), expected.len());
    for (row, &want) in expected.iter().enumerate() {
        assert_eq!(column.is_valid(row), !want.is_nan(), "row {row}");
        if column.is_valid(row) {
            assert_eq!(column.get_f64(row).to_bits(), want.to_bits(), "row {row}");
        }
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

// The numerator is the integer sum of the exact SMA(1) - SMA(3) numerator
// under the TRIMA weights. These input integers and their products fit i64.
fn reference(data: &[f64], row: usize, period: usize) -> f64 {
    if row < period + 1 {
        return f64::NAN;
    }
    let inner = period.div_ceil(2);
    let outer = period - inner + 1;
    let mut numerator = 0i64;
    for (lag, i) in (row + 1 - period..=row).rev().enumerate() {
        let weight = (lag + 1).min(inner).min(outer).min(period - lag);
        let difference = 2 * data[i] as i64 - data[i - 1] as i64 - data[i - 2] as i64;
        numerator += weight as i64 * difference;
    }
    numerator as f64 / (3 * inner * outer) as f64
}

#[test]
fn trima_signal_preserves_bits_with_linear_window_work() {
    const ROWS: usize = 5000;
    const CUT: usize = 1200;
    const PERIOD: usize = 500;
    const LIMIT: usize = 40_000;
    let data: Vec<_> = (0..ROWS)
        .map(|i| 100.0 + ((i * 29 + i / 7) % 83) as f64)
        .collect();
    let options = Default::default();
    let frame = prices(&data);
    let node: Ast = crate::bind_frame(
        &parse("macdext.signal:1,0,3,0,500,5").unwrap(),
        &|name| name == "close",
    )
    .unwrap();
    let expected: Vec<_> = (0..ROWS).map(|row| reference(&data, row, PERIOD)).collect();

    let (batch, reads) =
        measure_projection_reads(|| execute(&frame, &node, Default::default()).unwrap());
    assert!((ROWS..=LIMIT).contains(&reads), "batch read {reads} prices");
    assert_values(&batch, &expected);

    let ((captured, after, before), reads) = measure_projection_reads(|| {
        execute_with_states(&frame, &node, Default::default()).unwrap()
    });
    assert!(
        (ROWS..=LIMIT).contains(&reads),
        "capture read {reads} prices"
    );
    assert_values(&captured, &expected);

    // The previous checkpoint is obtained independently of the measured resume.
    let seed = capture(&frame, &node, CUT, options).unwrap().unwrap();
    let ((resumed, state), reads) = measure_projection_reads(|| {
        {
            let budget = &mut MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&frame, &workspace).with_options(options);
            crate::exec_resume::resume::execute_resume_in(frame, &node, &seed, CUT..ROWS, 0, budget)
        }
        .unwrap()
        .unwrap()
    });
    assert!(
        (ROWS - CUT..=LIMIT).contains(&reads),
        "block resume read {reads} prices"
    );
    assert_values(&resumed, &expected[CUT..]);
    assert_eq!(
        bits(state.state.as_deref().unwrap()),
        bits(after.as_deref().unwrap())
    );

    let mut cached = LiveFrame::new(prices(&data[..CUT])).unwrap();
    PreparedCache::prepare_in(&cached, &node, NAME, 0, options, &mut volas_core::MemoryBudget::host_default())
        .unwrap()
        .publish_in(&mut cached, &mut volas_core::MemoryBudget::host_default())
        .unwrap();
    let (_, reads) = measure_projection_reads(|| {
        for (row, &value) in data.iter().enumerate().skip(CUT) {
            cached
                .append_rows(&prices(&[value]), &mut MemoryBudget::host_default())
                .unwrap();
            let actual = advance_cached_in_budget(&mut cached, NAME, &node, (row, 0), None, &mut volas_core::MemoryBudget::host_default())
                .unwrap()
                .unwrap();
            assert!(
                matches!(actual, Scalar::F64(value) if value.to_bits() == expected[row].to_bits()),
                "row {row}"
            );
        }
    });
    assert!(
        (ROWS - CUT..=LIMIT).contains(&reads),
        "scalar resume read {reads} prices"
    );
    let (_, endpoints) = cached.computed_tail_in(NAME, ROWS - 2, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let current = endpoints.map(|state| {
        state.map(|state| {
            bits(
                state
                    .snapshot(0, &mut MemoryBudget::host_default())
                    .unwrap()
                    .as_ref(),
            )
        })
    });
    assert_eq!(
        current,
        [after, before].map(|state| state.as_deref().map(bits))
    );

    let replacement = data[ROWS - 1] + 1.0;
    cached
        .append_folded(&prices(&[replacement]), true, &mut MemoryBudget::host_default())
        .unwrap();
    let mut replaced = data.clone();
    replaced[ROWS - 1] = replacement;
    let (result, reads) =
        measure_projection_reads(|| advance_cached_in_budget(&mut cached, NAME, &node, (ROWS - 1, 0), None, &mut volas_core::MemoryBudget::host_default()));
    assert!(
        matches!(result.unwrap(), Some(Scalar::F64(value)) if value.to_bits() == reference(&replaced, ROWS - 1, PERIOD).to_bits())
    );
    assert!((1..=8).contains(&reads), "replacement read {reads} prices");
}
