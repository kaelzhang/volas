//! Round-3 correctness regression tests for `volas-compute`
//! (`CB-C1`, `CB-C2`, `CB-C3`, `CB-I2`, `CB-I3`, `AR-01`, `AR-08`, `AR-04`).

use volas_compute::indicators::{hhv, llv, macd, t3};
use volas_compute::kernels::ema_cascade;
use volas_compute::metadata::{sma_pass, DirectionalLine, MaStage, VolatilityCodec};
use volas_compute::resume::{
    CaptureRequest, IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorState, IndicatorStep,
    MaKind, RecursiveKind, StepOutcome,
};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::budget::MemoryBudget;
use volas_core::test_support::{measure, CountingAllocator};
use volas_core::{Column, NanPolicy, PhysicalRow, Reduction, Scalar, Validity, VolasError};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn state_word_bits(codec: &IndicatorCodec, state: &IndicatorState) -> Vec<u64> {
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(state, &mut words).unwrap();
    words.into_iter().map(f64::to_bits).collect()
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
            g.map(f64::to_bits),
            e.map(f64::to_bits),
            "{label}: row {row} mismatch (got {g:?}, expected {e:?})"
        );
    }
}

fn stream_f64_column(codec: &IndicatorCodec, cols: &[&Column], origin: usize) -> Vec<Option<f64>> {
    let len = cols[0].len();
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "stream reference").unwrap();
    let mut state = codec.start(origin, &mut res).unwrap();
    let input = IndicatorInput { columns: cols, origin: PhysicalRow(origin) };
    (0..len)
        .map(|row| step_f64(codec.step(&mut state, input, PhysicalRow(origin + row), &mut res).unwrap()))
        .collect()
}

/// `CB-C1`: Growing `Auxiliary::Fixed` for `Min`/`Max` via `Window::stage_extent`
/// must linearize a wrapped circular extrema queue (`head + len > extent`)
/// instead of raw-copying slots into a larger modulus.
#[test]
fn cb_c1_extrema_ring_wrapped_queue_survives_stage_extent_growth() {
    // Checkpoint layout for Reduction::{Min, Max}:
    // HEADER (31) + SUMMARY (COUNTS=14 + 3*SUMS=24 = 38) = 69,
    // followed by the circular extrema queue [head, len, (row, val) * extent].
    const AUX_OFFSET: usize = 31 + 38;
    const PERIOD: usize = 4;
    const PREFIX: usize = 3;

    type BatchFn = fn(&Column, usize, IndicatorOptions, &mut MemoryBudget) -> volas_core::Result<Column>;
    let cases: &[(Reduction, [f64; 6], BatchFn)] = &[
        (Reduction::Min, [10.0, 25.0, 40.0, 50.0, 60.0, 70.0], llv),
        (Reduction::Max, [70.0, 60.0, 40.0, 30.0, 25.0, 10.0], hhv),
    ];

    for &(reduction, series, batch_fn) in cases {
        let options = IndicatorOptions::default();
        let codec = IndicatorCodec::new(
            IndicatorKernel::WindowReduction { period: PERIOD, reduction },
            options,
        )
        .unwrap();
        let col = Column::f64(series.to_vec());

        let mut ref_budget = MemoryBudget::tracked();
        let expected = col_to_options(&batch_fn(&col, PERIOD, options, &mut ref_budget).unwrap());

        let budget = MemoryBudget::tracked();
        let mut res = budget.try_reserve(0, "cb_c1").unwrap();
        let prefix_state = codec.capture(&[&col], 0, 0..PREFIX, &mut res).unwrap();

        let mut words = vec![0.0; prefix_state.word_len()];
        codec.write_words(&prefix_state, &mut words).unwrap();

        assert_eq!(words[AUX_OFFSET], 0.0, "{reduction:?}: expected head=0");
        assert_eq!(words[AUX_OFFSET + 1], PREFIX as f64);
        for i in 0..PREFIX {
            assert_eq!(words[AUX_OFFSET + 2 + 2 * i], i as f64);
            assert_eq!(words[AUX_OFFSET + 3 + 2 * i].to_bits(), series[i].to_bits());
        }

        // Rotate valid circular queue to head=1, len=3 (head + len = 4 > extent = 3):
        //   slot 0 -> (row 2, series[2]), slot 1 -> (row 0, series[0]), slot 2 -> (row 1, series[1]).
        words[AUX_OFFSET..AUX_OFFSET + 8]
            .copy_from_slice(&[1.0, PREFIX as f64, 2.0, series[2], 0.0, series[0], 1.0, series[1]]);

        let mut restored = codec
            .restore(&words, &mut res)
            .expect("wrapped circular extrema checkpoint must be valid");
        let input = IndicatorInput { columns: &[&col], origin: PhysicalRow(0) };

        for (row, &exp) in expected.iter().enumerate().take(series.len()).skip(PREFIX) {
            let got = step_f64(codec.step(&mut restored, input, PhysicalRow(row), &mut res).unwrap());
            assert_eq!(
                got.map(f64::to_bits),
                exp.map(f64::to_bits),
                "CB-C1 ({reduction:?}): row {row} diverged after stage_extent growth \
                 (got {got:?}, expected {exp:?})",
            );
        }
    }
}

/// `CB-C2`: Dense batch fast paths gated only on `is_dense_within_band` (`<= 2^400`)
/// lose exact seed cancellation for `1e100 < |x| <= 2^400`, diverging from streaming `Stage`.
#[test]
fn cb_c2_large_within_band_cancellation_matches_streaming_across_ema_batch_paths() {
    let options = IndicatorOptions::default();
    let mut series = vec![0.0; 14];
    series[0] = 1e110;
    series[1] = 1.0;
    series[2] = -1e110;
    let col = Column::f64(series.clone());

    // 1. MACD(3, 4): streaming row 3 is 1/6 - 1/4 = -1/12; buggy batch returns 0.0.
    {
        let codec = IndicatorCodec::new(
            IndicatorKernel::Macd { fast: 3, slow: 4, signal: None, histogram: false },
            options,
        )
        .unwrap();
        let streamed = stream_f64_column(&codec, &[&col], 0);
        assert!(
            (streamed[3].unwrap() - (-1.0 / 12.0)).abs() < 1e-15,
            "expected streaming MACD row 3 to be -1/12, got {:?}",
            streamed[3]
        );
        let mut budget = MemoryBudget::tracked();
        let batch = macd(&col, 3, 4, options, &mut budget).unwrap();
        assert_opt_bits_eq(&col_to_options(&batch), &streamed, "CB-C2 Macd(3,4)");
    }

    // 2. MovingAverageDifference(EMA(3), EMA(4)): origin=0 (`macd_pass`) & origin=1 (`contiguous_difference`).
    {
        let codec = IndicatorCodec::new(
            IndicatorKernel::MovingAverageDifference {
                fast: MaStage::ema(3),
                slow: MaStage::ema(4),
                signal: None,
                histogram: false,
            },
            options,
        )
        .unwrap();
        for origin in [0usize, 1usize] {
            let streamed = stream_f64_column(&codec, &[&col], origin);
            let mut budget = MemoryBudget::tracked();
            let batch = codec.column(&[&col], PhysicalRow(origin), &mut budget).unwrap();
            assert_opt_bits_eq(
                &col_to_options(&batch),
                &streamed,
                &format!("CB-C2 MovingAverageDifference(EMA 3,4) origin={origin}"),
            );
        }
    }

    // 3. Tillson T3(period=3, vfactor=0.7): batch `t3_admitted_pass` vs streaming.
    {
        let codec = IndicatorCodec::new(
            IndicatorKernel::Tillson { period: 3, vfactor: 0.7 },
            options,
        )
        .unwrap();
        let streamed = stream_f64_column(&codec, &[&col], 0);
        assert!(
            streamed[12].unwrap() != 0.0,
            "expected streaming T3 row 12 to retain seed residual, got {:?}",
            streamed[12]
        );
        let mut budget = MemoryBudget::tracked();
        let batch = t3(&col, 3, 0.7, options, &mut budget).unwrap();
        assert_opt_bits_eq(&col_to_options(&batch), &streamed, "CB-C2 Tillson T3");
    }

    // 4. `ema_cascade::<2>` dense fast path (`average.rs:27-45`) vs non-dense Stage path.
    {
        let mut padded = Vec::with_capacity(series.len() + 1);
        padded.push(0.0);
        padded.extend_from_slice(&series);
        let padded_col =
            Column::f64_with(padded, Validity::missing_prefix(series.len() + 1, 1)).unwrap();

        let mut budget = MemoryBudget::tracked();
        let dense_out = ema_cascade::<2>(&col, 3, options, &mut budget).unwrap();
        let stage_out = ema_cascade::<2>(&padded_col, 3, options, &mut budget).unwrap();
        let expected: Vec<Option<f64>> = col_to_options(&stage_out).into_iter().skip(1).collect();
        assert!(
            expected[4].unwrap() != 0.0,
            "expected Stage-backed ema_cascade row 4 to retain seed residual, got {:?}",
            expected[4]
        );
        assert_opt_bits_eq(&col_to_options(&dense_out), &expected, "CB-C2 ema_cascade::<2>");
    }
}

/// `CB-C3`: When `Skew` projection hits a `SpillBudget` OOM, `Window::advance` must not
/// have mutated `self.auxiliary` (`FixedPowerSums`) in place before returning `Err`.
#[test]
fn cb_c3_skew_projection_spill_oom_preserves_step_atomicity() {
    const PERIOD: usize = 20;
    let codec = IndicatorCodec::new(
        IndicatorKernel::WindowReduction { period: PERIOD, reduction: Reduction::Skew },
        IndicatorOptions::default(),
    )
    .unwrap();

    // 20 widely spaced powers of 2 ensure the centered cube FixedInt has > 16
    // non-overlapping limbs, forcing `FixedPowerSums::project` to spill.
    let mut series: Vec<f64> = (0..PERIOD).map(|i| 2.0_f64.powi(900 - 100 * i as i32)).collect();
    series.push(2.0_f64.powi(850));
    series.push(2.0_f64.powi(750));
    let col = Column::f64(series);
    let input = IndicatorInput { columns: &[&col], origin: PhysicalRow(0) };

    let ample_budget = MemoryBudget::tracked();
    let mut ample_res = ample_budget.try_reserve(0, "cb_c3 ample").unwrap();
    let mut state = codec.start(0, &mut ample_res).unwrap();
    let mut control = codec.start(0, &mut ample_res).unwrap();

    for row in 0..PERIOD {
        let s = step_f64(codec.step(&mut state, input, PhysicalRow(row), &mut ample_res).unwrap());
        let c = step_f64(codec.step(&mut control, input, PhysicalRow(row), &mut ample_res).unwrap());
        assert_eq!(s.map(f64::to_bits), c.map(f64::to_bits));
    }

    let before_bits = state_word_bits(&codec, &state);
    let zero_budget = MemoryBudget::with_cap_and_quantum(0, 1);
    let mut zero_res = zero_budget.try_reserve(0, "cb_c3 spill oom").unwrap();
    let err = codec
        .step(&mut state, input, PhysicalRow(PERIOD), &mut zero_res)
        .expect_err("expected Skew projection spill OOM under 0-byte budget");
    assert!(matches!(&err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(state.cursor().next_row, PERIOD);
    assert_eq!(
        state_word_bits(&codec, &state),
        before_bits,
        "CB-C3: failed Skew step mutated auxiliary FixedPowerSums in place"
    );

    for row in PERIOD..col.len() {
        let got = step_f64(codec.step(&mut state, input, PhysicalRow(row), &mut ample_res).unwrap());
        let expected = step_f64(codec.step(&mut control, input, PhysicalRow(row), &mut ample_res).unwrap());
        assert_eq!(
            got.map(f64::to_bits),
            expected.map(f64::to_bits),
            "CB-C3: post-OOM Skew row {row} diverged (got {got:?}, expected {expected:?})"
        );
    }
    assert_eq!(state_word_bits(&codec, &state), state_word_bits(&codec, &control));
}

/// `CB-I2`: `MAVP` (EMA mode) `DenseEma` fast path must not accept `> 1e100` inputs
/// that require `StageSeed::residual`, otherwise marks at `max_period - 1` lose the
/// residual and miscompute subsequent cancellation (`0.0` vs `0.5`).
#[test]
fn cb_i2_mavp_dense_ema_preserves_seed_residual_at_marks() {
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp {
            min_period: 2,
            max_period: 4,
            matype: MaKind::Recursive(RecursiveKind::Ema),
        },
        IndicatorOptions::default(),
    )
    .unwrap();

    // All positive values in [2^-800, 2^900] enter `DenseEma::new`.
    // At mark row 3 (= max_period - 1), period-4 lane is still seeding with sum 2e110 + residual 2.0.
    let prices = Column::f64(vec![1e110, 2.0, 1e110, 1.0]);
    let selectors = Column::f64(vec![4.0, 4.0, 4.0, 4.0]);
    let cols = [&prices, &selectors];

    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "cb_i2 mavp").unwrap();
    let initial = codec.start(0, &mut res).unwrap();

    let captured = codec
        .prepare_capture(CaptureRequest {
            input: IndicatorInput { columns: &cols, origin: PhysicalRow(0) },
            rows: PhysicalRow(0)..PhysicalRow(4),
            marks: &[PhysicalRow(3)],
            initial: Some(&initial),
        })
        .unwrap()
        .capture(&mut res)
        .unwrap();

    let (mark_row, mut mark_state) = captured.marks.into_iter().next().unwrap();
    assert_eq!(mark_row, 3);

    let mut owned = codec.start(0, &mut res).unwrap();
    let base_input = IndicatorInput { columns: &cols, origin: PhysicalRow(0) };
    for row in 0..3 {
        codec.step(&mut owned, base_input, PhysicalRow(row), &mut res).unwrap();
    }

    // Resume both checkpoints on row 3 with `-2e110` to cancel the `2e110` seed sum.
    // Exact seed mean is `(2e110 + 2.0 - 2e110) / 4 = 0.5`; dropped residual yields `0.0`.
    let cancel_price = Column::f64(vec![-2e110]);
    let cancel_sel = Column::f64(vec![4.0]);
    let cancel_input = IndicatorInput {
        columns: &[&cancel_price, &cancel_sel],
        origin: PhysicalRow(3),
    };

    let expected = step_f64(codec.step(&mut owned, cancel_input, PhysicalRow(3), &mut res).unwrap());
    let got = step_f64(codec.step(&mut mark_state, cancel_input, PhysicalRow(3), &mut res).unwrap());

    assert_eq!(expected.map(f64::to_bits), Some(0.5_f64.to_bits()));
    assert_eq!(
        got.map(f64::to_bits),
        expected.map(f64::to_bits),
        "CB-I2: DenseEma mark dropped seed residual (got {got:?}, expected {expected:?})"
    );
}

/// `CB-I3`: `capture_ttm_squeeze` must not read prefix rows `0..rows.start` when
/// `rows.start > origin`, and must preserve `initial.cursor().history_start`.
#[test]
fn cb_i3_ttm_squeeze_capture_respects_row_start_and_preserves_history_start() {
    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "cb_i3 ttm").unwrap();

    for on in [false, true] {
        let codec = IndicatorCodec::new(
            IndicatorKernel::TtmSqueeze { period: 2, bb_mult: 2.0, kc_mult: 1.5, on },
            IndicatorOptions { nan_policy: NanPolicy::Raise, ..IndicatorOptions::default() },
        )
        .unwrap();

        let clean_h = vec![12.0, 13.5, 12.8, 14.4, 13.9, 15.7];
        let clean_l = vec![10.0, 11.2, 10.7, 12.1, 11.6, 13.2];
        let clean_c = vec![11.0, 12.5, 11.8, 13.4, 12.9, 14.7];

        let with_prefix = |prefix: [f64; 2], tail: &[f64]| {
            let mut v = prefix.to_vec();
            v.extend_from_slice(tail);
            Column::f64(v)
        };

        let clean_h_col = Column::f64(clean_h.clone());
        let clean_l_col = Column::f64(clean_l.clone());
        let clean_c_col = Column::f64(clean_c.clone());
        let mut ref_budget = MemoryBudget::tracked();
        let ref_vals = col_to_options(
            &codec
                .column(&[&clean_h_col, &clean_l_col, &clean_c_col], PhysicalRow(2), &mut ref_budget)
                .unwrap(),
        );

        // Case A & C: prefix rows 0..2 contain NaN under NanPolicy::Raise.
        let h_nan = with_prefix([f64::NAN, f64::NAN], &clean_h);
        let l_nan = with_prefix([f64::NAN, f64::NAN], &clean_l);
        let c_nan = with_prefix([f64::NAN, f64::NAN], &clean_c);
        let nan_cols = [&h_nan, &l_nan, &c_nan];

        let first = codec
            .prepare_capture(CaptureRequest {
                input: IndicatorInput { columns: &nan_cols, origin: PhysicalRow(0) },
                rows: PhysicalRow(2)..PhysicalRow(5),
                marks: &[],
                initial: None,
            })
            .unwrap()
            .capture(&mut res)
            .expect("CB-I3: fresh TtmSqueeze capture starting at row 2 must ignore NaNs in 0..2");

        assert_eq!(first.end.cursor().history_start, 2);
        assert_eq!(first.end.cursor().next_row, 5);
        assert_opt_bits_eq(&col_to_options(&first.values), &ref_vals[0..3], "CB-I3 fresh 2..5");

        let second = codec
            .prepare_capture(CaptureRequest {
                input: IndicatorInput { columns: &nan_cols, origin: PhysicalRow(0) },
                rows: PhysicalRow(5)..PhysicalRow(8),
                marks: &[PhysicalRow(7)],
                initial: Some(&first.end),
            })
            .unwrap()
            .capture(&mut res)
            .expect("CB-I3: resumed TtmSqueeze capture must not leak NaNs in 0..history_start");

        assert_eq!(
            second.end.cursor().history_start,
            2,
            "CB-I3: resumed TtmSqueeze end state lost initial.cursor.history_start"
        );
        assert_eq!(second.end.cursor().next_row, 8);
        assert_eq!(
            second.marks.as_slice()[0].1.cursor().history_start,
            2,
            "CB-I3: resumed TtmSqueeze mark lost initial.cursor.history_start"
        );
        assert_opt_bits_eq(&col_to_options(&second.values), &ref_vals[3..6], "CB-I3 resumed 5..8");

        // Case B: finite prefix rows 0..2 must not leak into fresh capture over 2..6.
        let h_fin = with_prefix([999.0, 999.0], &clean_h[..4]);
        let l_fin = with_prefix([990.0, 990.0], &clean_l[..4]);
        let c_fin = with_prefix([995.0, 995.0], &clean_c[..4]);
        let fin_cols = [&h_fin, &l_fin, &c_fin];

        let fresh = codec
            .prepare_capture(CaptureRequest {
                input: IndicatorInput { columns: &fin_cols, origin: PhysicalRow(0) },
                rows: PhysicalRow(2)..PhysicalRow(6),
                marks: &[],
                initial: None,
            })
            .unwrap()
            .capture(&mut res)
            .unwrap();
        assert_opt_bits_eq(
            &col_to_options(&fresh.values),
            &ref_vals[0..4],
            &format!("CB-I3 TtmSqueeze(on={on}) finite prefix isolation"),
        );
    }
}

/// `AR-01`: OOM during `HeldVec::try_grow` (via ADXR lag and Volatility seed growth)
/// must leave prior retained elements intact so retrying with ample budget matches control.
#[test]
fn ar_01_held_vec_grow_oom_preserves_adxr_and_volatility_history() {
    let ample = MemoryBudget::tracked();
    let mut ample_res = ample.try_reserve(0, "ar_01 ample").unwrap();
    let zero = MemoryBudget::with_cap_and_quantum(0, 1);
    let mut zero_res = zero.try_reserve(0, "ar_01 zero").unwrap();

    // 1. ADXR lag growth via `Direction::advance` -> `lag.try_grow`.
    {
        const PERIOD: usize = 8;
        let codec = IndicatorCodec::new(
            IndicatorKernel::Directional { line: DirectionalLine::Adxr, period: PERIOD },
            IndicatorOptions::default(),
        )
        .unwrap();
        let mut state = codec.start(0, &mut ample_res).unwrap();
        let mut control = codec.start(0, &mut ample_res).unwrap();
        let bar = |row: usize| {
            let base = 100.0 + (row as f64) * 0.75 + ((row % 5) as f64) * 0.4;
            [Some(base + 2.5), Some(base - 1.5), Some(base + 0.5)]
        };

        for row in 0..2 * PERIOD {
            let v = bar(row);
            assert_eq!(
                codec.advance_row(&mut state, row, &v, Clock::Observations, &mut ample_res).unwrap(),
                codec.advance_row(&mut control, row, &v, Clock::Observations, &mut ample_res).unwrap(),
            );
        }

        let before = state_word_bits(&codec, &state);
        let err = codec
            .advance_row(&mut state, 2 * PERIOD, &bar(2 * PERIOD), Clock::Observations, &mut zero_res)
            .expect_err("expected ADXR lag growth refusal under 0-byte budget");
        assert!(matches!(err, VolasError::Memory(_)));
        assert_eq!(state_word_bits(&codec, &state), before);

        for row in 2 * PERIOD..3 * PERIOD + 4 {
            let v = bar(row);
            assert_eq!(
                codec.advance_row(&mut state, row, &v, Clock::Observations, &mut ample_res).unwrap(),
                codec.advance_row(&mut control, row, &v, Clock::Observations, &mut ample_res).unwrap(),
                "AR-01 ADXR row {row} diverged after growth OOM"
            );
        }
        assert_eq!(state_word_bits(&codec, &state), state_word_bits(&codec, &control));
    }

    // 2. Volatility seed growth via `VolatilityActivity::advance` -> `seed.try_push` -> `try_grow`.
    {
        const PERIOD: usize = 8;
        let codec = IndicatorCodec::new(
            IndicatorKernel::Volatility(VolatilityCodec::atr(PERIOD)),
            IndicatorOptions::default(),
        )
        .unwrap();
        let mut state = codec.start(0, &mut ample_res).unwrap();
        let mut control = codec.start(0, &mut ample_res).unwrap();
        let bar = |row: usize| {
            let base = 50.0 + (row as f64) * 1.25;
            [Some(base + 3.0), Some(base - 2.0), Some(base + 0.25)]
        };

        let v0 = bar(0);
        codec.advance_row(&mut state, 0, &v0, Clock::Observations, &mut ample_res).unwrap();
        codec.advance_row(&mut control, 0, &v0, Clock::Observations, &mut ample_res).unwrap();

        let before = state_word_bits(&codec, &state);
        let err = codec
            .advance_row(&mut state, 1, &bar(1), Clock::Observations, &mut zero_res)
            .expect_err("expected Volatility seed growth refusal under 0-byte budget");
        assert!(matches!(err, VolasError::Memory(_)));
        assert_eq!(state_word_bits(&codec, &state), before);

        for row in 1..PERIOD + 5 {
            let v = bar(row);
            assert_eq!(
                codec.advance_row(&mut state, row, &v, Clock::Observations, &mut ample_res).unwrap(),
                codec.advance_row(&mut control, row, &v, Clock::Observations, &mut ample_res).unwrap(),
                "AR-01 ATR row {row} diverged after growth OOM"
            );
        }
        assert_eq!(state_word_bits(&codec, &state), state_word_bits(&codec, &control));
    }
}

/// `AR-08`: Restored ADXR checkpoints must restore `scan_lag_bound` to `period`
/// so advancing `lag` grows geometrically (`O(log period)` allocations) rather than
/// reallocating by `+1` on every single bar (`O(period)` allocations / `O(period^2)` copies).
#[test]
fn ar_08_adxr_restore_grows_lag_geometrically_not_linearly() {
    const PERIOD: usize = 64;
    let codec = IndicatorCodec::new(
        IndicatorKernel::Directional { line: DirectionalLine::Adxr, period: PERIOD },
        IndicatorOptions::default(),
    )
    .unwrap();
    let bar = |row: usize| {
        let base = 100.0 + (row as f64) * 0.5 + ((row % 7) as f64) * 0.3;
        [Some(base + 2.0), Some(base - 1.0), Some(base + 0.5)]
    };

    let budget = MemoryBudget::tracked();
    let mut res = budget.try_reserve(0, "ar_08 adxr").unwrap();
    let mut control = codec.start(0, &mut res).unwrap();

    // Advance 2*PERIOD rows so `lag` holds 1 entry (`count = 1 < PERIOD`).
    for row in 0..2 * PERIOD {
        codec.advance_row(&mut control, row, &bar(row), Clock::Observations, &mut res).unwrap();
    }

    let mut words = vec![0.0; control.word_len()];
    codec.write_words(&control, &mut words).unwrap();
    let mut restored = codec.restore(&words, &mut res).unwrap();

    // Geometric doubling from cap=1 to cap=64 takes 6 allocations;
    // buggy `scan_lag_bound = 0` reallocates on every bar (63 allocations).
    let (restored_last, alloc_calls, _) = measure(|| {
        let mut last = StepOutcome::Value(None);
        for row in 2 * PERIOD..3 * PERIOD {
            last = codec
                .advance_row(&mut restored, row, &bar(row), Clock::Observations, &mut res)
                .unwrap();
        }
        last
    });

    assert!(
        alloc_calls <= 10,
        "AR-08: restored ADXR performed {alloc_calls} heap allocations over {PERIOD} lag steps \
         (expected geometric doubling <= 10; scan_lag_bound=0 causes per-bar linear growth)"
    );

    let mut control_last = StepOutcome::Value(None);
    for row in 2 * PERIOD..3 * PERIOD {
        control_last = codec
            .advance_row(&mut control, row, &bar(row), Clock::Observations, &mut res)
            .unwrap();
    }
    assert_eq!(restored_last, control_last);
    assert_eq!(state_word_bits(&codec, &restored), state_word_bits(&codec, &control));
}

/// `AR-04`: When `sma_pass` hits a `SpillBudget` OOM after reserving its `OutBuf`,
/// the early `?` error path must shrink the reservation so zero bytes leak on `res`.
#[test]
fn ar_04_sma_pass_spill_oom_does_not_leak_reservation() {
    const PERIOD: usize = 20;
    let data: Vec<f64> = (0..PERIOD).map(|i| 2.0_f64.powi(900 - 100 * i as i32)).collect();
    let out_bytes = (data.len() * std::mem::size_of::<f64>()) as u64;

    // Budget fits `OutBuf` exactly (160 bytes) with 0 headroom for `SpillBudget`.
    let budget = MemoryBudget::with_cap_and_quantum(out_bytes, 1);
    let mut res = budget.try_reserve(0, "ar_04 sma").unwrap();

    let err = sma_pass(&data, PERIOD, &mut res)
        .expect_err("expected SMA recovery spill OOM when budget only fits OutBuf");
    assert!(matches!(&err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(
        res.logical_bytes(),
        0,
        "AR-04: sma_pass leaked {} logical bytes on OutBuf spill error path",
        res.logical_bytes()
    );
    assert_eq!(
        budget.report().reserved_bytes,
        0,
        "AR-04: sma_pass leaked {} reserved bytes on budget after spill OOM",
        budget.report().reserved_bytes
    );
}
