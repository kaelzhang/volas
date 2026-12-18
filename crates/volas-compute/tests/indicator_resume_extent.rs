use volas_compute::indicators;
use volas_compute::metadata::{DirectionalLine, MaStage};
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, DType, MemoryBudget, Reduction, Scalar, VolasError};
use volas_compute::Clock;

fn workspace(bytes: u128) -> AdmittedWorkspace {
    let cap = u64::try_from(bytes).ok();
    MemoryBudget::with_cap(cap).workspace("test indicator state")
}

#[test]
fn huge_adxr_has_no_lag_allocation_before_the_first_adx() {
    let columns = [3.0, 1.0, 2.0].map(|x| Column::f64(vec![x; 10]));
    let inputs = columns.each_ref();
    let codec = IndicatorCodec::new(
        IndicatorKernel::Directional { line: DirectionalLine::Adxr, period: 100_000_000 },
        Default::default(),
    ).unwrap();
    assert_eq!(codec.peak_state_bytes_for_prefix(11).unwrap(), 0);
    let batch = codec.column(&inputs, volas_core::PhysicalRow(0), &mut MemoryBudget::with_cap(Some(4096))).unwrap();
    let ws_pass = workspace(4096);
    let pass = codec
        .prepare_capture(volas_compute::CaptureRequest {
            input: volas_compute::IndicatorInput { columns: &inputs, origin: volas_core::PhysicalRow(0) },
            rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(10),
            marks: &[volas_core::PhysicalRow(2), volas_core::PhysicalRow(4), volas_core::PhysicalRow(6)],
            initial: None,
        })
        .unwrap()
        .capture(&ws_pass)
        .unwrap();
    assert_eq!(pass.marks.len(), 3);
    assert!(pass.end.word_len() < 100);
    for row in 0..10 {
        assert_eq!(batch.numeric_scalar_at(row).unwrap(), Scalar::NA(DType::F64));
        assert_eq!(pass.values.numeric_scalar_at(row).unwrap(), Scalar::NA(DType::F64));
    }
    let storage = workspace(0);
    let mut after = vec![0.0; pass.end.word_len()];
    codec.write_words(&pass.end, &mut after).unwrap();
    let mut state = codec.restore(&after, &storage).unwrap();
    assert_eq!(codec.advance_row(&mut state, 10, &[Some(3.0), Some(1.0), Some(2.0)],
        Clock::Observations, &storage).unwrap(), StepOutcome::Value(None));
    assert_eq!(state.cursor().next_row, 11);
}

#[test]
fn sparse_rating_never_reserves_an_unreached_lag() {
    let rows = 400;
    let close = Column::f64_with(vec![2.0; rows],
        volas_core::Validity::from_valid_iter(rows, std::iter::repeat_n(false, rows)).unwrap()).unwrap();
    let high = Column::f64(vec![3.0; rows]);
    let low = Column::f64(vec![1.0; rows]);
    let codec = IndicatorCodec::new(IndicatorKernel::Directional { line: DirectionalLine::Adxr, period: 100 },
        Default::default()).unwrap();
    let storage = workspace(0);
    let state = codec.capture(&[&high, &low, &close], 0, 0..rows, &storage).unwrap();
    assert_eq!(state.word_len(), codec.state_words_for_prefix(0).unwrap());
    assert_eq!(state.cursor().next_row, rows);
}

#[test]
fn rating_state_grows_only_after_adx_and_resumes_across_warmup() {
    let columns = [3.0, 1.0, 2.0].map(|x| Column::f64(vec![x; 15]));
    let inputs = columns.each_ref();
    let codec = IndicatorCodec::new(IndicatorKernel::Directional { line: DirectionalLine::Adxr, period: 3 },
        Default::default()).unwrap();
    let storage = workspace(16_384);
    let pass = codec
        .prepare_capture(volas_compute::CaptureRequest {
            input: volas_compute::IndicatorInput { columns: &inputs, origin: volas_core::PhysicalRow(20) },
            rows: volas_core::PhysicalRow(20)..volas_core::PhysicalRow(35),
            marks: &[25, 26, 27, 28, 29].map(volas_core::PhysicalRow),
            initial: None,
        })
        .unwrap()
        .capture(&storage)
        .unwrap();
    let marks: Vec<Vec<f64>> = pass.marks.as_slice().iter().map(|(_, s)| {
        let mut w = vec![0.0; s.word_len()];
        codec.write_words(s, &mut w).unwrap();
        w
    }).collect();
    assert!(marks[0].len() < marks[1].len());
    assert!(marks[1].len() < marks[2].len());
    assert!(marks[2].len() < marks[3].len());
    assert_eq!(marks[3].len(), marks[4].len());
    let mut state = codec.restore(&marks[0], &workspace(0)).unwrap();
    for local in 5..15 {
        let storage = workspace(codec.peak_state_bytes_for_prefix(local + 1).unwrap());
        let value = codec.advance_row(&mut state, 20 + local, &[Some(3.0), Some(1.0), Some(2.0)],
            Clock::Observations, &storage).unwrap();
        assert_eq!(value, StepOutcome::Value(pass.values.is_valid(local).then(|| pass.values.get_f64(local))));
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();
        drop(state);
        state = codec.restore(&words, &storage).unwrap();
    }
}

#[test]
fn a_short_window_restores_with_its_retained_extent() {
    let price = Column::f64((0..20).map(f64::from).collect());
    for kernel in [
        IndicatorKernel::MovingAverage(MaStage::new(100_000_000, 0).unwrap()),
        IndicatorKernel::WindowReduction { period: 100_000_000, reduction: Reduction::Max },
    ] {
        let codec = IndicatorCodec::new(kernel, Default::default()).unwrap();
        let cap = codec.peak_state_bytes_for_prefix(price.len()).unwrap();
        assert!(cap < 1024);
        let storage = workspace(cap + 80);
        let state = codec.capture(&[&price], 0, 0..price.len(), &storage).unwrap();
        let mut words = vec![0.0; state.word_len()];
        assert_eq!(words.len(), codec.state_words_for_prefix(price.len()).unwrap());
        assert!(words.len() < 160);
        codec.write_words(&state, &mut words).unwrap();
        drop(state);
        let next_bytes = codec.peak_state_bytes_for_prefix(21).unwrap();
        // A restored extent is still live while the next extent is staged.
        // The fresh-prefix quote alone cannot fund that transaction.
        let try_advance = |bytes| {
            let ws = workspace(bytes);
            let mut state = codec.restore(&words, &ws).unwrap();
            let result = codec.advance_row(&mut state, 20, &[Some(20.0)], codec.clock(), &ws);
            (state, result)
        };
        let (state, refused) = try_advance(next_bytes);
        assert!(matches!(refused, Err(VolasError::Memory(_))));
        let mut after_refusal = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut after_refusal).unwrap();
        assert_eq!(after_refusal.iter().map(|word| word.to_bits()).collect::<Vec<_>>(),
            words.iter().map(|word| word.to_bits()).collect::<Vec<_>>());
        assert!(matches!(try_advance(cap + next_bytes - 1).1, Err(VolasError::Memory(_))));
        assert_eq!(try_advance(cap + next_bytes + 80).1.unwrap(), StepOutcome::Value(None));
    }
}

#[test]
fn flow_state_reads_first_price_without_its_volume() {
    let high = Column::f64(vec![3.0, 4.0, 3.0]);
    let low = Column::f64(vec![1.0, 2.0, 1.0]);
    let close = Column::f64(vec![2.0, 3.0, 2.0]);
    let wide_volume = Column::i64(vec![i64::MAX, 10, 10]);
    let volume = Column::f64(vec![f64::NAN, 10.0, 10.0]);
    let options = volas_compute::IndicatorOptions { nan_policy: volas_core::NanPolicy::Raise, ..Default::default() };
    let storage = workspace(1 << 16);
    let mfi = [&high, &low, &close, &volume];
    let vr = [&close, &volume];
    for (kernel, inputs, value) in [
        (IndicatorKernel::MoneyFlowIndex { period: 2 }, mfi.as_slice(), 60.0),
        (IndicatorKernel::VolumeRatio { period: 2 }, vr.as_slice(), 100.0),
    ] {
        let codec = IndicatorCodec::new(kernel, options).unwrap();
        let mut wide = inputs.to_vec();
        *wide.last_mut().unwrap() = &wide_volume;
        let error = codec
            .prepare_capture(volas_compute::CaptureRequest {
                input: volas_compute::IndicatorInput { columns: &wide, origin: volas_core::PhysicalRow(0) },
                rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(3),
                marks: &[volas_core::PhysicalRow(1)],
                initial: None,
            })
            .and_then(|p| p.capture(&storage))
            .err().expect("the whole input column must fit the arithmetic domain");
        assert!(matches!(error, volas_core::VolasError::PrecisionLoss(message)
            if message.ends_with(" at row 0")));
        let output = codec
            .prepare_capture(volas_compute::CaptureRequest {
                input: volas_compute::IndicatorInput { columns: inputs, origin: volas_core::PhysicalRow(0) },
                rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(3),
                marks: &[volas_core::PhysicalRow(1)],
                initial: None,
            })
            .unwrap()
            .capture(&storage)
            .unwrap();
        assert_eq!(output.values.null_count(), 2);
        assert_eq!(output.values.get_f64(2).to_bits(), f64::to_bits(value));
    }
}

#[test]
fn five_typed_indicators_restore_from_every_anchor_and_match_their_original_kernels() {
    let n = 48;
    let close: Vec<_> = (0..n).map(|i| 20.0 + (i * 13 % 17) as f64 * 0.125).collect();
    let high: Vec<_> = close.iter().enumerate().map(|(i, x)| x + 1.0 + (i % 3) as f64 * 0.25).collect();
    let low: Vec<_> = close.iter().map(|x| x - 0.75).collect();
    let volume: Vec<_> = (0..n).map(|i| (i * 3 % 19) as f64 + 100.0).collect();
    let columns = [&high, &low, &close, &volume].map(|values| Column::f64(values.clone()));
    let side = [&columns[2], &columns[3]];
    let columns = columns.each_ref();
    let period = 5;
    let marks = [4, 12, 29];
    let storage = workspace(1 << 20);
    let opts = volas_compute::IndicatorOptions::default();
    let mut ref_budget = MemoryBudget::with_cap(Some(1 << 20));
    let expected_cases = [
        (
            IndicatorKernel::MassIndex { period },
            &columns[..2],
            indicators::mass_index(columns[0], columns[1], period, 0, opts, &mut ref_budget).unwrap(),
        ),
        (
            IndicatorKernel::ChaikinMoneyFlow { period },
            &columns[..],
            indicators::cmf(columns[0], columns[1], columns[2], columns[3], period, 0, opts, &mut ref_budget).unwrap(),
        ),
        (
            IndicatorKernel::VolumeRatio { period },
            &side[..],
            indicators::vr(side[0], side[1], period, 0, opts, &mut ref_budget).unwrap(),
        ),
        (
            IndicatorKernel::Coppock { period, long: 4, short: 2 },
            &columns[2..3],
            indicators::coppock(columns[2], period, 4, 2, 0, opts, &mut ref_budget).unwrap(),
        ),
        (
            IndicatorKernel::MoneyFlowIndex { period },
            &columns[..],
            indicators::mfi(columns[0], columns[1], columns[2], columns[3], period, 0, opts, &mut ref_budget).unwrap(),
        ),
    ];
    for (kernel, inputs, expected) in expected_cases {
        let mut budget = MemoryBudget::with_cap(Some(1 << 20));
        let codec = IndicatorCodec::new(kernel, Default::default()).unwrap();
        let batch = codec.column(inputs, volas_core::PhysicalRow(0), &mut budget).unwrap();
        let mark_rows: Vec<_> = marks.iter().map(|&m| volas_core::PhysicalRow(m)).collect();
        let pass = codec
            .prepare_capture(volas_compute::CaptureRequest {
                input: volas_compute::IndicatorInput { columns: inputs, origin: volas_core::PhysicalRow(0) },
                rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(n),
                marks: &mark_rows,
                initial: None,
            })
            .unwrap()
            .capture(&storage)
            .unwrap();
        assert_eq!(pass.marks.len(), marks.len());
        for row in 0..n {
            assert_eq!(batch.is_valid(row), pass.values.is_valid(row), "row {row}");
            assert_eq!(batch.is_valid(row), expected.is_valid(row), "row {row}");
            if expected.is_valid(row) {
                let exp = expected.get_f64(row);
                if exp.is_nan() {
                    assert!(batch.get_f64(row).is_nan(), "row {row}");
                    assert!(pass.values.get_f64(row).is_nan(), "row {row}");
                } else {
                    assert_eq!(batch.get_f64(row).to_bits(), exp.to_bits(), "row {row}");
                    assert_eq!(pass.values.get_f64(row).to_bits(), exp.to_bits(), "row {row}");
                }
            }
        }
        for (end, mark_state) in pass.marks.as_slice().iter() {
            let mut words_buf = vec![0.0; mark_state.word_len()];
            codec.write_words(mark_state, &mut words_buf).unwrap();
            let words = words_buf.as_slice();
            let end = *end;
            let mut live = codec.restore(words, &storage).unwrap();
            let mut row = [None; 4];
            for (value, column) in row.iter_mut().zip(inputs) { *value = Some(column.get_f64(end)); }
            let value = codec.advance_row(&mut live, end, &row[..inputs.len()], codec.clock(), &storage).unwrap();
            let StepOutcome::Value(val) = value else {
                panic!("unexpected rescale decline at row {end}");
            };
            assert_eq!(val.map(f64::to_bits), batch.is_valid(end).then(|| batch.get_f64(end).to_bits()));
        }
    }
}
