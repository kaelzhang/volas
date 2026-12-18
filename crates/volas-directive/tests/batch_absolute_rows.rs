use volas_core::{Column, DataFrame, MemoryBudget, NanPolicy, Validity, VolasError};
use volas_compute::IndicatorOptions;
use volas_directive::{live::LiveFrame, parse, stringify, Ast, ServiceError};

fn with_origin(raw: DataFrame, origin: usize) -> LiveFrame {
    let mut budget = MemoryBudget::host_default();
    let mut cols = Vec::with_capacity(raw.width());
    for col in raw.columns() {
        let joined = Column::join_segments_in(
            &[
                volas_core::column::ColumnSegment::Missing(origin),
                volas_core::column::ColumnSegment::Slice(col, 0..col.len()),
            ],
            &mut budget,
        )
        .unwrap();
        cols.push(joined);
    }
    let full = DataFrame::new(raw.names().to_vec(), cols, None).unwrap();
    let live = LiveFrame::new(full).unwrap();
    live.slice_rows(origin, origin + raw.height(), &mut budget).unwrap()
}

trait TestFrameExecution {
    fn execute_from(
        &self,
        _frame: &DataFrame,
        _offset: usize,
        node: &Ast,
        options: IndicatorOptions,
        _extra: usize,
    ) -> volas_core::Result<Column>;
}

impl TestFrameExecution for LiveFrame {
    fn execute_from(
        &self,
        _frame: &DataFrame,
        _offset: usize,
        node: &Ast,
        options: IndicatorOptions,
        _extra: usize,
    ) -> volas_core::Result<Column> {
        let mut budget = MemoryBudget::host_default();
        let mut live = self.slice_rows(0, self.height(), &mut budget).unwrap();
        let req = stringify(node);
        live.with_series(
            &req,
            Some(options),
            &mut budget,
            |err| match err {
                ServiceError::Core(e) => e,
                other => VolasError::Value(other.to_string()),
            },
            |series, _| Ok(series.data().clone()),
        )
        .map(|(col, _)| col)
    }
}

const ORIGIN: usize = 400;
const BAD: usize = 120;
const ROWS: usize = 280;

fn frame(column: impl Fn() -> Column) -> LiveFrame {
    let names = ["open", "high", "low", "close", "volume", "periods"];
    let raw = DataFrame::new(
        names.map(str::to_owned).into(),
        names.map(|_| column()).into(),
        None,
    )
    .unwrap();
    with_origin(raw, ORIGIN)
}

#[test]
fn batch_kernel_errors_report_absolute_rows_after_a_head_cut() {
    let data = frame(|| {
        let mut values = vec![5.0; ROWS];
        values[BAD] = f64::NAN;
        let validity =
            Validity::from_valid_iter(ROWS, (0..ROWS).map(|row| row != BAD - 3)).unwrap();
        Column::f64_with(values, validity).unwrap()
    });
    let options = IndicatorOptions {
        nan_policy: NanPolicy::Raise,
        ..Default::default()
    };
    let retained = data.slice_rows(7, ROWS, &mut volas_core::MemoryBudget::host_default()).unwrap();
    let expected = format!(" at row {}", ORIGIN + BAD);
    let mut failures = Vec::new();
    for expression in [
        "ema:8",
        "smma:8",
        "ma:3,2",
        "ma:3,7",
        "mavp:2,4,0@close,periods",
        "mavp:2,4,1@close,periods",
        "minmax.min:8",
        "llv:8",
        "hhv:8",
        "donchian.lower:8",
        "minmax.max:8",
        "donchian.upper:8",
        "midpoint:8",
        "midprice:8",
        "donchian:8",
        "aroon.up:8",
        "aroon.down:8",
        "aroonosc:8",
        "alma:8",
        "swma",
        "vortex.plus",
        "vortex.minus",
        "brar.ar",
        "brar.br",
        "cdp",
        "cdp.ah",
        "cdp.nh",
        "cdp.nl",
        "cdp.al",
        "mike.weakr:8",
        "mike.midr:8",
        "mike.strongr:8",
        "mike.weaks:8",
        "mike.mids:8",
        "mike.strongs:8",
        "ttm_squeeze.on",
        "ttm_squeeze",
        "pivot_points",
        "pivot_points.r1",
        "pivot_points.s1",
        "pivot_points.r2",
        "pivot_points.s2",
        "pivot_points.r3",
        "pivot_points.s3",
        "ichimoku.tenkan",
        "ichimoku.kijun",
        "ichimoku.senkou_a",
        "ichimoku.senkou_b",
        "ichimoku.chikou",
        "pivothigh:8,3",
        "pivotlow:8,3",
        "psy",
        "chop:8",
        "rci:8",
        "iii",
        "cci:8",
        "imi:8",
        "cmf",
        "kst",
        "emv:8",
        "mass_index",
        "tsi",
        "trix:8",
        "beta:5@close,open",
        "accbands.upper",
        "accbands.lower",
        "mfi:8",
        "ultosc",
        "vr",
        "coppock",
        "relative_vigor.signal",
        "relative_vigor",
        "wvad",
        "median:8",
        "quantile:8",
        "skew:8",
        "kurt:8",
        "sem:8",
        "dev:8",
        "mode:8",
        "cdl.doji",
        "cdl.morningstar",
        "keltner",
        "atr:8",
        "natr:8",
        "keltner.upper",
        "keltner.lower",
        "kcw",
        "supertrend",
        "supertrend.direction",
        "apo",
        "dma",
        "dma.ama",
        "macdext",
        "macdext.signal",
        "macdext.histogram",
        "macd",
        "macd.signal",
        "macd.histogram",
        "macdfix",
        "macdfix.signal",
        "macdfix.histogram",
        "tr",
        "kdj.j",
        "kdj.k",
        "kdj.d",
        "crsi",
        "sar",
        "sarext",
        "asi",
        "efi",
        "hv:8",
        "mom:8",
        "roc:8",
        "rocp:8",
        "rocr:8",
        "rocr100:8",
        "vwma:8",
        "dpo:8",
        "willr:8",
        "maxindex:8",
        "minindex:8",
        "minmaxindex.max:8",
        "minmaxindex.min:8",
        "linearreg:8",
        "linearreg_slope:8",
        "linearreg_intercept:8",
        "linearreg_angle:8",
        "tsf:8",
        "correl:5@close,open",
        "stddev:8",
        "cog:8",
        "avgprice",
        "medprice",
        "typprice",
        "wclprice",
        "bop",
        "hma:8",
        "bbi",
        "dkx",
        "dkx.ma",
        "ppo",
        "ppo:3,5,1",
        "bias",
        "rsv:8",
        "stoch.d",
        "stoch.k",
        "stochf.d",
        "stochf.k",
        "stochrsi.d",
        "stochrsi.k",
        "stoch_momentum",
        "stoch_momentum.signal",
        "rsi:8",
        "cmo:8",
        "plus_dm:8",
        "minus_dm:8",
        "plus_di:8",
        "minus_di:8",
        "dx:8",
        "adx:8",
        "adxr:8",
        "ht_dcperiod",
        "ht_dcphase",
        "ht_phasor",
        "ht_phasor.quadrature",
        "ht_sine",
        "ht_sine.leadsine",
        "ht_trendline",
        "ht_trendmode",
        "mama",
        "mama.fama",
        "ad",
        "adosc",
        "obv",
        "pvt",
        "nvi",
        "pvi",
        "wad",
        "t3:8",
        "t3:5,0.6",
        "wma:8",
        "dema:8",
        "tema:8",
        "trima:8",
        "kama:8",
        "boll",
        "boll.upper",
        "boll.lower",
        "accbands",
        "bbw",
        "sum:8",
        "var:8",
    ] {
        let node = match parse(expression) {
            Ok(node) => node,
            Err(error) => {
                failures.push(format!("{expression}: parse: {error}"));
                continue;
            }
        };
        for frame in [&data, &retained] {
            match frame.execute_from(frame.frame(), 0, &node, options, 0) {
                Err(VolasError::Value(message)) if message.ends_with(&expected) => (),
                Err(error) => {
                    failures.push(format!("{expression} (origin {}): {error}", frame.origin()))
                }
                Ok(_) => failures.push(format!(
                    "{expression} (origin {}): no diagnostic",
                    frame.origin()
                )),
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn expression_operand_errors_report_absolute_rows_at_the_read() {
    let wide = frame(|| {
        let mut values = vec![5; ROWS];
        values[BAD] = i64::MAX;
        Column::i64(values)
    });
    let min = frame(|| {
        let mut values = vec![5; ROWS];
        values[BAD] = i64::MIN;
        Column::i64(values)
    });
    let expected = format!(" at row {}", ORIGIN + BAD);
    for (expression, data, expect_precision) in [
        ("ema:3@(close+1)", &wide, true),
        ("ema:3@(-close)", &min, false),
    ] {
        let data = data.slice_rows(7, ROWS, &mut volas_core::MemoryBudget::host_default()).unwrap();
        let error = data
            .execute_from(
                data.frame(),
                0,
                &parse(expression).unwrap(),
                Default::default(),
                0,
            )
            .unwrap_err();
        if expect_precision {
            assert!(
                matches!(&error, VolasError::PrecisionLoss(message) if message.ends_with(&expected)),
                "{expression}: {error}"
            );
        } else {
            assert!(
                matches!(&error, VolasError::Overflow(message) if message.ends_with(&expected)),
                "{expression}: {error}"
            );
        }
    }
}

#[test]
fn lagged_change_reports_the_absolute_row_of_a_failed_read() {
    let options = IndicatorOptions {
        nan_policy: NanPolicy::Raise,
        ..Default::default()
    };
    let data = frame(|| {
        let mut values = vec![5.0; ROWS];
        values[BAD] = f64::NAN;
        Column::f64(values)
    });
    let node = parse("change:3").unwrap();
    let retained = data.slice_rows(7, ROWS, &mut volas_core::MemoryBudget::host_default()).unwrap();
    for frame in [&data, &retained] {
        let error = frame
            .execute_from(frame.frame(), 0, &node, options, 0)
            .unwrap_err();
        assert!(
            matches!(&error, VolasError::Value(message) if message.ends_with(&format!(" at row {}", ORIGIN + BAD))),
            "{error}"
        );
    }
}

#[test]
fn lagged_change_reports_i64_precision_at_the_failing_absolute_step() {
    let data = frame(|| {
        let mut values = vec![5; ROWS];
        values[BAD] = i64::MAX;
        Column::i64(values)
    });
    let node = parse("change:3").unwrap();
    let retained = data.slice_rows(7, ROWS, &mut volas_core::MemoryBudget::host_default()).unwrap();
    for frame in [&data, &retained] {
        let error = frame
            .execute_from(frame.frame(), 0, &node, Default::default(), 0)
            .unwrap_err();
        assert!(
            matches!(&error, VolasError::PrecisionLoss(message) if message.ends_with(&format!(" at row {}", ORIGIN + BAD))),
            "{error}"
        );
    }
}

#[test]
fn comparison_and_rank_branches_keep_their_row_semantics_at_nonzero_origin() {
    let data = frame(|| {
        let mut values = vec![5.0; ROWS];
        values[BAD] = f64::NAN;
        Column::f64(values)
    });
    let options = IndicatorOptions {
        nan_policy: NanPolicy::Raise,
        ..Default::default()
    };
    let cut = 7;
    let retained = data.slice_rows(cut, ROWS, &mut volas_core::MemoryBudget::host_default()).unwrap();
    for expression in [
        "style.bullish",
        "style.bearish",
        "repeat:2@close",
    ] {
        let node = parse(expression).unwrap();
        let full = data.execute_from(data.frame(), 0, &node, options, 0).unwrap();
        let sliced = retained
            .execute_from(retained.frame(), 0, &node, options, 0)
            .unwrap();
        let row = BAD - cut;
        assert_eq!(sliced.is_valid(row), full.is_valid(BAD), "{expression}");
        if full.is_valid(BAD) {
            assert_eq!(
                sliced.get_f64(row).to_bits(),
                full.get_f64(BAD).to_bits(),
                "{expression}"
            );
        }
        assert!(full.is_valid(BAD));
    }
    let rank_node = parse("rank:8").unwrap();
    for frame_in in [&data, &retained] {
        let err = frame_in
            .execute_from(frame_in.frame(), 0, &rank_node, options, 0)
            .unwrap_err();
        assert!(
            matches!(&err, VolasError::Value(message) if message.ends_with(&format!(" at row {}", ORIGIN + BAD))),
            "rank:8 under Raise must report absolute row: {err}"
        );
    }
    let propagate = IndicatorOptions {
        nan_policy: NanPolicy::Propagate,
        ..Default::default()
    };
    let rank_full = data.execute_from(data.frame(), 0, &rank_node, propagate, 0).unwrap();
    let rank_sliced = retained
        .execute_from(retained.frame(), 0, &rank_node, propagate, 0)
        .unwrap();
    assert!(rank_full.is_valid(BAD) && rank_full.get_f64(BAD).is_nan());
    assert!(rank_sliced.is_valid(BAD - cut) && rank_sliced.get_f64(BAD - cut).is_nan());
    let increase_node = parse("increase:1").unwrap();
    let expected = format!(" at row {}", ORIGIN + BAD);
    for clock in [volas_compute::Clock::Observations, volas_compute::Clock::Positions] {
        let clock_options = IndicatorOptions { window_clock: clock, ..options };
        for frame in [&data, &retained] {
            let error = frame
                .execute_from(frame.frame(), 0, &increase_node, clock_options, 0)
                .unwrap_err();
            assert!(
                matches!(&error, VolasError::Value(message) if message.ends_with(&expected)),
                "{clock:?}: {error}"
            );
        }
    }
}

#[test]
fn mavp_reports_the_absolute_row_of_an_invalid_period_operand() {
    let mut periods = vec![4.0; ROWS];
    periods[BAD] = f64::NAN;
    let raw = DataFrame::new(
        vec!["close".into(), "periods".into()],
        vec![Column::f64(vec![5.0; ROWS]), Column::f64(periods)],
        None,
    )
    .unwrap();
    let data = with_origin(raw, ORIGIN);
    let expected = format!(" at row {}", ORIGIN + BAD);
    let options = IndicatorOptions {
        nan_policy: NanPolicy::Raise,
        ..Default::default()
    };
    let retained = data.slice_rows(7, ROWS, &mut volas_core::MemoryBudget::host_default()).unwrap();
    for matype in [0, 1] {
        let node = parse(&format!("mavp:2,6,{matype}@close,periods")).unwrap();
        for frame in [&data, &retained] {
            let error = frame
                .execute_from(frame.frame(), 0, &node, options, 0)
                .unwrap_err();
            assert!(
                matches!(&error, VolasError::Value(message) if message.ends_with(&expected)),
                "{error}"
            );
        }
    }
}
