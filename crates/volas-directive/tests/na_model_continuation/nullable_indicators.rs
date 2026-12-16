fn nullable_bars() -> DataFrame {
    nullable_bars_with_nan(None)
}

fn nullable_bars_with_nan(nan_row: Option<usize>) -> DataFrame {
    let names = ["high", "low", "close", "volume", "open"];
    let columns = names.iter().enumerate().map(|(slot, _)| {
        let values = (0..96).map(|row| {
            let close = 50.0 + (row as f64 * 0.43).sin() + row as f64 / 32.0;
            match slot {
                0 => close + 1.0 + (row % 5) as f64 / 8.0,
                1 => close - 1.0 - (row % 3) as f64 / 8.0,
                2 if nan_row == Some(row) => NAN,
                2 => close,
                3 => 100.0 + ((row * 13) % 23) as f64,
                _ => close + (row as f64 * 0.21).cos() / 4.0,
            }
        }).collect::<Vec<_>>();
        let gaps = [[0, 37, 90], [0, 43, 91], [1, 41, 92], [0, 47, 93], [2, 45, 94]];
        let validity = Validity::from_valid_iter(values.len(), (0..values.len()).map(|row| {
            !gaps[slot].contains(&row)
        })).unwrap();
        Column::f64_with(values, validity).unwrap()
    }).collect();
    DataFrame::new(names.map(str::to_owned).to_vec(), columns, None).unwrap()
}

fn assert_indicator_continuation(expressions: &[&str]) {
    assert_indicator_continuation_with_clocks(expressions, true);
}

fn assert_indicator_continuation_with_clocks(expressions: &[&str], position_recursion: bool) {
    use volas_compute::Clock;

    let data = nullable_bars();
    let since = 0;
    let end = data.height();
    for (recursive_clock, window_clock) in [
        (Clock::Observations, Clock::Observations),
        (Clock::Positions, Clock::Positions),
        (Clock::Positions, Clock::Observations),
    ] {
        if !position_recursion && recursive_clock == Clock::Positions { continue; }
        let options = IndicatorOptions { recursive_clock, window_clock, ..IndicatorOptions::default() };
        for &expression in expressions {
            let node = directive(expression);
            let full = execute(&data, &node, options).unwrap_or_else(|error| panic!("{expression}: {error}"));
            let (captured, after, _) = execute_with_states(&data, &node, options).unwrap();
            assert_eq!(float_bits(&captured), float_bits(&full), "{expression} capture");
            assert!((80..end).any(|row| full.is_valid(row)), "{expression} never became ready");
            let after = words_bits(&after.expect("final math state"));
            for cut in [1, 2, 37, 41, 42, 43, 89, 92, 93] {
                let prior = capture(&data, &node, cut, options).unwrap().expect("typed seed or active state");
                assert!(prior.state.is_some(), "{expression} used raw replay at {cut}");
                let (tail, point) = {
                    let budget = &mut MemoryBudget::host_default();
                    let workspace = budget.workspace("directive resume");
                    let frame = crate::operands::Frame::new(&data, &workspace).with_options(options);
                    crate::exec_resume::resume::execute_resume_in(frame, &node, &prior, cut..end, since, budget)
                }.unwrap_or_else(|error| panic!("{expression} at {cut}: {error}")).expect("range continuation");
                assert_eq!(float_bits(&tail), float_bits(&full.slice(cut, end).unwrap()), "{expression} at {cut}");
                assert_eq!(words_bits(point.state.as_deref().unwrap()), after, "{expression} state at {cut}");
            }

            let mut cached = LiveFrame::new(data.slice_data(0, 89).unwrap()).unwrap();
            let node = install_for_step(&mut cached, expression, options);
            for row in 89..end {
                cached.append_rows(&data.slice_data(row, row + 1).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
                let output = advance_one(&mut cached, &node).unwrap().expect("cache step publishes NA or a value");
                match (output, full.numeric_scalar_at(row).unwrap()) {
                    (Scalar::NA(actual), Scalar::NA(expected)) => assert_eq!(actual, expected, "{expression} at {row}"),
                    (Scalar::F64(actual), Scalar::F64(expected)) => {
                        assert_eq!(actual.to_bits(), expected.to_bits(), "{expression} at {row}");
                    }
                    pair => panic!("{expression} at {row}: {pair:?}"),
                }
            }
            assert_cache_endpoints(&cached, &node, options);
        }
    }
}

#[test]
fn average_difference_and_percentage_resume_across_na_gaps() {
    assert_indicator_continuation(&[
        "apo:6,2,1", "apo:6,2,0", "macdext:6,0,2,1", "macdext.signal:6,0,2,1,3,5",
        "macdext.histogram:6,0,2,1,3,1", "ppo:6,2,0", "ppo:6,2,2", "ppo:6,2,1", "bias:4", "dma.ama:5,2,3",
    ]);
}

#[test]
fn stochastic_observes_extrema_on_rows_without_close() {
    assert_indicator_continuation(&[
        "stochf.d:3,2,0", "stoch.k:3,2,1", "stoch.d:3,2,0,2,1",
        "stochrsi.k:3,3", "stochrsi.d:3,3,2,1", "stoch_momentum:3,2", "stoch_momentum.signal:3,2,2",
    ]);
}

#[test]
fn gain_loss_and_directional_resume_across_independent_na_gaps() {
    assert_indicator_continuation(&[
        "rsi:3", "cmo:3", "plus_dm:3", "minus_dm:3", "plus_di:3", "minus_di:3", "dx:3", "adx:3", "adxr:3",
    ]);
}

#[test]
fn hilbert_outputs_resume_across_na_gaps() {
    assert_indicator_continuation_with_clocks(&[
        "ht_dcperiod", "ht_dcphase", "ht_phasor", "ht_phasor.quadrature", "ht_sine", "ht_sine.leadsine",
        "ht_trendline", "ht_trendmode", "mama", "mama.fama",
    ], false);
}

#[test]
fn volatility_resumes_close_only_and_true_range_only_observations() {
    assert_indicator_continuation(&[
        "atr:3", "natr:3", "keltner:3", "keltner.upper:3,2", "keltner.lower:3,2", "kcw:3,2",
        "supertrend:3", "supertrend.direction:3",
    ]);
}

#[test]
fn cumulative_lines_resume_across_independent_na_gaps() {
    assert_indicator_continuation(&["ad", "adosc:2,4", "obv", "pvt", "nvi", "pvi", "wad"]);
}

#[test]
fn raw_stochastic_lines_keep_typed_warmup_and_remain_stateless() {
    let data = nullable_bars();
    let options = IndicatorOptions::default();
    let [high, low, close] = ["high", "low", "close"].map(|name| data.column(name).unwrap());
    let rsv = volas_compute::IndicatorCodec::new(
        volas_compute::IndicatorKernel::Rsv { period: 3 }, options,
    ).unwrap().column(&[high, low, close], 0, &mut MemoryBudget::host_default()).unwrap();
    let stochastic = eval(&data, "stochf.d:3,1,0");
    for (expression, expected) in [("rsv:3", &rsv), ("stochf.k:3", &stochastic)] {
        let node = directive(expression);
        let (values, after, before) = execute_with_states(&data, &node, options).unwrap();
        assert_same(&values, expected);
        assert!(after.is_none() && before.is_none());
    }
}

#[test]
fn nullable_indicators_do_not_read_the_na_payload() {
    let bars = |payload| {
        let close = vec![5.0, 6.0, 8.0, 9.0, 10.0, payload, 11.0, 13.0, 13.5, 14.0, 16.0, 17.0];
        let mask = Validity::from_valid_iter(close.len(), (0..close.len()).map(|row| row != 5)).unwrap();
        DataFrame::new(
            vec!["high".into(), "low".into(), "close".into()],
            vec![Column::f64(vec![20.0; close.len()]), Column::f64(vec![1.0; close.len()]),
                 Column::f64_with(close, mask).unwrap()],
            None,
        ).unwrap()
    };
    let data = bars(0.0);
    let changed_payload = bars(NAN);
    for text in ["willr:2", "dpo:3", "cci:3", "mom:2"] {
        let actual = eval(&data, text);
        assert!(!actual.is_valid(0), "{text} warm-up");
        assert!(!actual.is_valid(5), "{text} gap");
        assert!(actual.is_valid(actual.len() - 1), "{text} recovery");
        assert_same(&actual, &eval(&changed_payload, text));
    }
    for text in ["willr:2", "cci:3"] {
        let node = directive(text);
        let point = capture(&data, &node, 5, IndicatorOptions::default()).unwrap().unwrap();
        assert!(point.state.is_some(), "{text} checkpoint");
        let (tail, _) = resume(&data, &node, &point, 5..data.height(), 0);
        assert_same(&tail, &eval(&data, text).slice(5, data.height()).unwrap());
    }
}

#[test]
fn registered_classic_kernels_share_values_and_borrowed_endpoints() {
    assert_indicator_continuation(&[
        "tr", "kdj.k:4,2", "kdj.d:4,2,2", "kdj.j:4,2,2",
        "macd:6,2", "macd.signal:6,2,3", "macd.histogram:6,2,3",
        "macdfix", "macdfix.signal:3", "macdfix.histogram:3",
        "mom:3", "roc:3", "rocp:3", "rocr:3", "rocr100:3", "hv:3", "vwma:3",
        "willr:3", "dpo:5", "maxindex:4", "minindex:4", "minmaxindex.max:4", "minmaxindex.min:4",
        "linearreg:4", "linearreg_slope:4", "linearreg_intercept:4", "linearreg_angle:4", "tsf:4",
        "correl:4@close,open", "stddev:4,2", "cog:4",
        "avgprice", "medprice", "typprice", "wclprice", "bop",
        "hma:4", "bbi:2,3,4,5", "dkx@open,high,low,close", "dkx.ma:3", "efi:3",
    ]);
    assert_indicator_continuation_with_clocks(&["crsi:3,2,4", "sar", "sarext", "asi"], false);

    let data = nullable_bars();
    let [o, h, l, c] = ["open", "high", "low", "close"].map(|name| data.column(name).unwrap());
    let expected = volas_compute::indicators::dkx_ma(o, h, l, c, 3, 0,
        IndicatorOptions::default(), &mut MemoryBudget::host_default()).unwrap();
    assert_same(&eval(&data, "dkx.ma:3@open,high,low,close"), &expected);
}

#[test]
fn state_kernels_resume_with_priced_nullable_columns() {
    let data = nullable_bars_with_nan(Some(64));
    let since = 0;
    let end = data.height();
    let cut = 60;
    for nan_policy in [NanPolicy::Propagate, NanPolicy::Omit] {
        let options = IndicatorOptions { nan_policy, ..IndicatorOptions::default() };
        for text in [
            "accbands.upper:3", "accbands.lower:3", "tsi:4,3", "mass_index:3", "trix:3", "vr:3",
            "coppock:3,4,2", "relative_vigor:3", "relative_vigor.signal:3", "wvad:3",
            "mfi:3", "ultosc:3,4,5", "cci:3", "imi:3", "cmf:3", "kst", "emv:3", "beta:3@close,open",
        ] {
            let node = directive(text);
            let full = execute(&data, &node, options).unwrap();
            let point = capture(&data, &node, cut, options).unwrap().unwrap();
            assert!(point.state.is_some(), "{text}");
            assert_eq!(point.raw_rows, 0, "{text}");
            let mut budget = MemoryBudget::with_cap(Some(1));
            let remaining = budget.remaining();
            let result = {
                let budget = &mut budget;
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&data, &workspace).with_options(options);
                crate::exec_resume::resume::execute_resume_in(frame, &node, &point, cut..end, since, budget)
            };
            assert!(matches!(result, Err(VolasError::Memory(_))), "{text}");
            assert_eq!(budget.remaining(), remaining);
            let (tail, next) = {
                let budget = &mut MemoryBudget::host_default();
                let workspace = budget.workspace("directive resume");
                let frame = crate::operands::Frame::new(&data, &workspace).with_options(options);
                crate::exec_resume::resume::execute_resume_in(frame, &node, &point, cut..end, since, budget)
            }.unwrap().unwrap();
            assert_eq!(float_bits(&tail), float_bits(&full.slice(cut, end).unwrap()), "{text}");
            assert!(next.state.is_some(), "{text}");
            assert_eq!(next.at, since + end - 1, "{text}");
        }
    }
}

#[test]
fn momentum_preflights_input_before_publishing_an_endpoint() {
    let large = (1i64 << 53) + 1;
    let data = DataFrame::new(
        vec!["close".into()], vec![Column::i64(vec![1, large, 4, 8])], None,
    ).unwrap();
    let options = IndicatorOptions::default();
    let text = "mom:2";
    let node = directive(text);
    let prefix = data.slice_data(0, 3).unwrap();
    assert!(matches!(execute(&prefix, &node, options), Err(VolasError::PrecisionLoss(message)) if message.ends_with("at row 1")));
    let clean = DataFrame::new(
        vec!["close".into()], vec![Column::i64(vec![1, 2, 4, large])], None,
    ).unwrap();
    let good = clean.slice_data(0, 3).unwrap();
    assert_eq!(float_bits(&execute(&good, &node, options).unwrap()), [None, None, Some(3.0f64.to_bits())]);

    let prior = capture(&good, &node, 2, options).unwrap().unwrap();
    let (ok, next) = resume(&good, &node, &prior, 2..3, 0);
    assert_eq!(float_bits(&ok), [Some(3.0f64.to_bits())]);
    let bad = {
        let budget = &mut MemoryBudget::host_default();
        let workspace = budget.workspace("directive resume");
        let frame = crate::operands::Frame::new(&clean, &workspace).with_options(options);
        crate::exec_resume::resume::execute_resume_in(frame, &node, &next, 3..4, 0, budget)
    }.unwrap_err();
    assert!(matches!(bad, VolasError::PrecisionLoss(ref message) if message.ends_with("at row 3")));

    let live_input = DataFrame::new(
        vec!["close".into()], vec![Column::i64_from_options([None, Some(1), Some(large), Some(4), Some(large)])], None,
    ).unwrap();
    let mut budget = MemoryBudget::host_default();
    let mut cached = LiveFrame::new(live_input.slice_data(0, 2).unwrap()).unwrap();
    let bound = install_for_step(&mut cached, text, options);
    cached.append_rows(&live_input.slice_data(2, 3).unwrap(), &mut budget).unwrap();
    let before = cached.continuation(&mut budget).unwrap();
    let bad = advance_one(&mut cached, &bound).unwrap_err();
    assert!(matches!(bad, VolasError::PrecisionLoss(ref message) if message.ends_with("at row 2")));
    assert_eq!(cached.continuation(&mut budget).unwrap(), before);
    cached.apply_cell_writes(vec![volas_core::CellWrite {
        col: 0, rows: vec![2], values: Column::i64(vec![2]),
    }], &mut budget).unwrap();
    assert!(matches!(advance_one(&mut cached, &bound).unwrap(), Some(Scalar::NA(_))));
    cached.append_rows(&live_input.slice_data(3, 4).unwrap(), &mut budget).unwrap();
    assert_eq!(advance_one(&mut cached, &bound).unwrap(), Some(Scalar::F64(3.0)));
    let mut saved = cached.computed_state_binding(CACHE, false).unwrap().clone();
    assert_eq!(saved.phase, CheckpointPhase::Forming);
    cached.append_rows(&live_input.slice_data(4, 5).unwrap(), &mut budget).unwrap();
    saved.phase = CheckpointPhase::Closed;
    let bad = advance_one(&mut cached, &bound).unwrap_err();
    assert!(matches!(bad, VolasError::PrecisionLoss(ref message) if message.ends_with("at row 4")));
    assert_eq!(cached.computed_state_binding(CACHE, false), Some(&saved));
}

#[test]
fn true_range_preflights_close_and_reads_the_previous_complete_bar() {
    let large = (1i64 << 53) + 1;
    let text = "tr";
    let options = IndicatorOptions::default();
    for (first_close, expected_last) in [(large, 5.0_f64), (2, 5.0), (1, 6.0)] {
        let data = DataFrame::new(
            vec!["high".into(), "low".into(), "close".into()],
            vec![Column::i64_from_options([Some(8), Some(7), None, Some(7)]),
                Column::i64(vec![0, 1, 1, 3]), Column::i64(vec![4, first_close, 2, 5])],
            None,
        ).unwrap();
        let mut cached = LiveFrame::new(data.slice_data(0, 1).unwrap()).unwrap();
        let node = install_for_step(&mut cached, text, options);
        let mut budget = MemoryBudget::host_default();
        for row in 1..3 {
            cached.append_rows(&data.slice_data(row, row + 1).unwrap(), &mut budget).unwrap();
            if first_close == large && row == 1 {
                let batch = execute(&data, &node, options).unwrap_err();
                assert!(matches!(batch, VolasError::PrecisionLoss(message) if message.ends_with("at row 1")));
                let before = cached.continuation(&mut budget).unwrap();
                let step = advance_one(&mut cached, &node).unwrap_err();
                assert!(matches!(step, VolasError::PrecisionLoss(message) if message.ends_with("at row 1")));
                assert_eq!(cached.continuation(&mut budget).unwrap(), before);
                cached.apply_cell_writes(vec![volas_core::CellWrite {
                    col: 2, rows: vec![1], values: Column::i64(vec![2]),
                }], &mut budget).unwrap();
            }
            assert!(advance_one(&mut cached, &node).unwrap().is_some());
        }
        let known = [None, Some(6.0f64.to_bits()), None];
        assert_eq!(float_bits(cached.frame().column(CACHE).unwrap()), known);

        cached.append_rows(&data.slice_data(3, 4).unwrap(), &mut budget).unwrap();
        let expected = [known[0], known[1], known[2], Some(expected_last.to_bits())];
        let tabular = cached.data_frame_in(&mut budget).unwrap();
        assert_eq!(float_bits(&execute(&tabular, &node, options).unwrap()), expected);
        drop(tabular);
        assert!(advance_one(&mut cached, &node).unwrap().is_some());
        assert_eq!(float_bits(cached.frame().column(CACHE).unwrap()), expected);
    }
}

#[test]
fn candle_registry_dispatches_plain_and_bound_penetration_entries() {
    use volas_compute::indicators::{cdl_doji, cdl_morningstar};

    let data = nullable_bars();
    let [o, h, l, c] = ["open", "high", "low", "close"].map(|name| data.column(name).unwrap());
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::host_default();
    let doji = cdl_doji(o, h, l, c, 0, options, &mut budget).unwrap();
    assert_same(&eval(&data, "style.doji"), &doji);
    for (text, penetration) in [("style.morningstar", 0.3), ("style.morningstar:0.6", 0.6)] {
        let expected = cdl_morningstar(o, h, l, c, penetration, 0, options, &mut budget).unwrap();
        assert_same(&eval(&data, text), &expected);
    }
}

#[test]
fn cached_tr_and_willr_refresh_require_complete_hlc_observations() {
    let f64_col = |values: &[Option<f64>]| {
        let valid = Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
        Column::f64_with(values.iter().map(|v| v.unwrap_or(0.0)).collect(), valid).unwrap()
    };
    let hlc = |h: &[Option<f64>], l: &[Option<f64>], c: &[Option<f64>]| {
        DataFrame::new(
            vec!["high".into(), "low".into(), "close".into()],
            vec![f64_col(h), f64_col(l), f64_col(c)],
            None,
        ).unwrap()
    };
    let options = IndicatorOptions::default();

    // tr (lookback = 1, warm_span = 4): rows 1..=4 have close only (high/low NA).
    // Modifying row 5 forces recompute_stale with vr = 5 > 4 over short slice 1..7.
    let mut cached_tr = LiveFrame::new(hlc(
        &[Some(10.0), None, None, None, None, Some(12.0), Some(14.0)],
        &[Some(8.0), None, None, None, None, Some(10.0), Some(11.0)],
        &[Some(9.0), Some(9.0), Some(9.0), Some(9.0), Some(9.0), Some(11.0), Some(12.0)],
    )).unwrap();
    let tr_node = directive("tr");
    install(&mut cached_tr, &tr_node, options);
    {
        let values = f64_col(&[Some(10.0), None, None, None, None, Some(13.0), Some(14.0)]);
        let budget = &mut volas_core::MemoryBudget::host_default();
        cached_tr.stage_mutation_in(budget, |candidate, scope| {
            candidate.stage_data_column_in("high", values, 5, scope)
        }).and_then(|(candidate, ())| cached_tr.commit_staged_candidate(candidate, None, budget))
    }.unwrap();
    refresh(&mut cached_tr);
    let tr_expected = [None, None, None, None, None, Some(4.0f64.to_bits()), Some(3.0f64.to_bits())];
    assert_eq!(float_bits(cached_tr.frame().column(CACHE).unwrap()), tr_expected);
    assert_same(cached_tr.frame().column(CACHE).unwrap(), &eval(cached_tr.frame(), "tr"));

    // willr:3 (lookback = 2, warm_span = 6): rows 2..=6 have high/low only (close NA).
    // Modifying row 7 forces recompute_stale with vr = 7 > 6 over short slice 1..9.
    let mut cached_willr = LiveFrame::new(hlc(
        &[Some(10.0), Some(12.0), Some(11.0), Some(11.0), Some(11.0), Some(11.0), Some(11.0), Some(14.0), Some(16.0)],
        &[Some(8.0), Some(9.0), Some(9.0), Some(9.0), Some(9.0), Some(9.0), Some(9.0), Some(10.0), Some(11.0)],
        &[Some(9.0), Some(10.0), None, None, None, None, None, Some(12.0), Some(13.0)],
    )).unwrap();
    let willr_node = directive("willr:3");
    install(&mut cached_willr, &willr_node, options);
    {
        let values = f64_col(&[Some(10.0), Some(12.0), Some(11.0), Some(11.0), Some(11.0), Some(11.0), Some(11.0), Some(16.0), Some(16.0)]);
        let budget = &mut volas_core::MemoryBudget::host_default();
        cached_willr.stage_mutation_in(budget, |candidate, scope| {
            candidate.stage_data_column_in("high", values, 7, scope)
        }).and_then(|(candidate, ())| cached_willr.commit_staged_candidate(candidate, None, budget))
    }.unwrap();
    refresh(&mut cached_willr);
    assert_eq!(float_bits(cached_willr.frame().column(CACHE).unwrap())[7], Some((-50.0f64).to_bits()));
    assert_same(cached_willr.frame().column(CACHE).unwrap(), &eval(cached_willr.frame(), "willr:3"));

    // Stateless rsv:3 and stochf.k:3 hit recompute_stale directly on append with vr = 7 > 6.
    let rsv_data = hlc(
        &[Some(10.0), Some(12.0), Some(11.0), Some(11.0), Some(11.0), Some(11.0), Some(11.0), Some(16.0)],
        &[Some(8.0), Some(9.0), Some(9.0), Some(9.0), Some(9.0), Some(9.0), Some(9.0), Some(10.0)],
        &[Some(9.0), Some(10.0), None, None, None, None, None, Some(12.0)],
    );
    for expr in ["rsv:3", "stochf.k:3"] {
        let mut cached = LiveFrame::new(rsv_data.slice_data(0, 7).unwrap()).unwrap();
        let node = directive(expr);
        install(&mut cached, &node, options);
        cached.append_rows(&rsv_data.slice_data(7, 8).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        refresh(&mut cached);
        assert_eq!(float_bits(cached.frame().column(CACHE).unwrap())[7], Some(50.0f64.to_bits()), "{expr}");
        assert_same(cached.frame().column(CACHE).unwrap(), &eval(&rsv_data, expr));
    }
}

#[test]
fn cached_cdp_and_pivot_points_match_batch_under_observation_clock() {
    let f64_col = |values: &[Option<f64>]| {
        let valid = Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
        Column::f64_with(values.iter().map(|v| v.unwrap_or(0.0)).collect(), valid).unwrap()
    };
    let data = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![
            f64_col(&[Some(10.0), None, None, None, None, Some(12.0)]),
            f64_col(&[Some(8.0), None, None, None, None, Some(10.0)]),
            f64_col(&[Some(9.0), None, None, None, None, Some(11.0)]),
        ],
        None,
    ).unwrap();
    let options = IndicatorOptions::default();
    let expected = [None, None, None, None, None, Some(9.0f64.to_bits())];
    for expr in ["cdp", "pivot_points"] {
        let mut cached = LiveFrame::new(data.slice_data(0, 5).unwrap()).unwrap();
        let node = directive(expr);
        install(&mut cached, &node, options);
        cached.append_rows(&data.slice_data(5, 6).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
        refresh(&mut cached);
        assert_eq!(float_bits(cached.frame().column(CACHE).unwrap()), expected, "{expr}");
        assert_same(cached.frame().column(CACHE).unwrap(), &eval(&data, expr));
    }
}

#[test]
fn efi_directive_honors_recursive_clock_positions_on_batch_resume_and_step() {
    use volas_compute::Clock;

    let f64_col = |values: &[Option<f64>]| {
        let valid = Validity::from_valid_iter(values.len(), values.iter().map(Option::is_some)).unwrap();
        Column::f64_with(values.iter().map(|v| v.unwrap_or(0.0)).collect(), valid).unwrap()
    };
    let data = DataFrame::new(
        vec!["close".into(), "volume".into()],
        vec![
            f64_col(&[Some(0.0), Some(1.0), Some(4.0), Some(9.0), None, Some(18.0)]),
            f64_col(&[Some(1.0), Some(1.0), Some(1.0), Some(1.0), None, Some(1.0)]),
        ],
        None,
    ).unwrap();
    let node = directive("efi:3");

    for (recursive_clock, expected_last) in [
        (Clock::Observations, 6.0_f64),
        (Clock::Positions, 7.0_f64),
    ] {
        let options = IndicatorOptions { recursive_clock, ..IndicatorOptions::default() };
        let expected = [None, None, None, Some(3.0_f64.to_bits()), None, Some(expected_last.to_bits())];

        let batch = execute(&data, &node, options).unwrap();
        assert_eq!(float_bits(&batch), expected, "{recursive_clock:?} batch");

        let prior = capture(&data, &node, 4, options).unwrap().expect("efi checkpoint before NA gap");
        let (tail, _) = {
            let budget = &mut MemoryBudget::host_default();
            let workspace = budget.workspace("directive resume");
            let frame = crate::operands::Frame::new(&data, &workspace).with_options(options);
            crate::exec_resume::resume::execute_resume_in(frame, &node, &prior, 4..data.height(), 0, budget)
        }.unwrap().expect("efi range resume");
        assert_eq!(float_bits(&tail), expected[4..], "{recursive_clock:?} resume");

        let mut cached = LiveFrame::new(data.slice_data(0, 4).unwrap()).unwrap();
        let bound = install_for_step(&mut cached, "efi:3", options);
        for (row, &expected_row) in expected.iter().enumerate().take(data.height()).skip(4) {
            cached.append_rows(&data.slice_data(row, row + 1).unwrap(), &mut volas_core::MemoryBudget::host_default()).unwrap();
            let stepped = advance_one(&mut cached, &bound).unwrap().expect("efi cache step");
            match (stepped, expected_row) {
                (Scalar::NA(volas_core::DType::F64), None) => {}
                (Scalar::F64(actual), Some(bits)) => {
                    assert_eq!(actual.to_bits(), bits, "{recursive_clock:?} step row {row}");
                }
                pair => panic!("{recursive_clock:?} step row {row}: {pair:?}"),
            }
        }
        assert_eq!(float_bits(cached.frame().column(CACHE).unwrap()), expected, "{recursive_clock:?} cached");
    }

    let bars = nullable_bars();
    let positioned = IndicatorOptions { recursive_clock: Clock::Positions, ..IndicatorOptions::default() };
    for text in [
        "sar", "sarext", "asi", "crsi:3,2,4", "trix:2", "tsi:4,3",
        "ht_dcperiod", "mama", "ma:3,7", "stochrsi.d:4,4,2,7", "mavp:2,4,7@close,volume",
    ] {
        let error = execute(&bars, &directive(text), positioned).unwrap_err();
        assert!(matches!(error, VolasError::Directive(_)), "{text}: {error}");
        assert!(error.to_string().contains("recursive_clock=positions"), "{text}: {error}");
    }
}
