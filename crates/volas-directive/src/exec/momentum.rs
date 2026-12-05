//! Command dispatch — MACD, bands, stochastic & candlestick patterns, and the
//! momentum oscillators (group 2 of the exec_command family chain).

use super::*;
use volas_core::Result;
use crate::types::ArgValue;
use volas_compute::raw::indicators as ind;
use volas_core::Column;

pub(super) fn dispatch(
    ops: &Operands,
    name: &str,
    sub: Option<&str>,
    args: &[ArgValue],
) -> Result<Column> {
    let close = |i| ops.f64(i, "close");
    let f64col = |v: Vec<f64>| Ok(Column::f64(v));
    let boolcol = |v: Vec<Option<bool>>| Ok(Column::bool_from_options(v));
    match (name, sub) {
        ("macd", None) => f64col(ind::macd(
            &close(0)?,
            arg_usize(args, 0),
            arg_usize(args, 1),
        )),
        ("macd", Some("signal")) => f64col(ind::macd_signal(
            &close(0)?,
            arg_usize(args, 0),
            arg_usize(args, 1),
            arg_usize(args, 2),
        )),
        ("macd", Some("histogram")) => f64col(ind::macd_histogram(
            &close(0)?,
            arg_usize(args, 0),
            arg_usize(args, 1),
            arg_usize(args, 2),
        )),

        // MACDFIX: MACD with fast/slow fixed at 12/26; only the signal period is
        // configurable. Reuses the (verified) macd line / signal / histogram.
        ("macdfix", None) => f64col(ind::macd(&close(0)?, 12, 26)),
        ("macdfix", Some("signal")) => f64col(ind::macd_signal(
            &close(0)?,
            12,
            26,
            arg_usize(args, 0),
        )),
        ("macdfix", Some("histogram")) => f64col(ind::macd_histogram(
            &close(0)?,
            12,
            26,
            arg_usize(args, 0),
        )),

        ("boll", None) => f64col(ind::boll(&close(0)?, arg_usize(args, 0), ops.origin())),
        ("boll", Some("upper")) => f64col(ind::boll_upper(
            &close(0)?,
            arg_usize(args, 0),
            arg_f64(args, 1),
            ops.origin(),
        )),
        ("boll", Some("lower")) => f64col(ind::boll_lower(
            &close(0)?,
            arg_usize(args, 0),
            arg_f64(args, 1),
            ops.origin(),
        )),
        ("bbw", _) => f64col(ind::bbw(&close(0)?, arg_usize(args, 0), ops.origin())),

        ("accbands", None) => f64col(ind::accbands_middle(
            &close(0)?,
            arg_usize(args, 0),
            ops.origin(),
        )),
        ("accbands", Some(band @ ("upper" | "lower"))) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            f64col(ind::accbands_band_pass(
                &high,
                &low,
                arg_usize(args, 0),
                ops.origin(),
                band == "upper",
                ops.input_fact_with_floor() == Some(volas_core::missing::InputFact::WithinBand),
                &mut (),
            ))
        }

        ("rsv", _) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            f64col(ind::rsv(&high, &low, &close, arg_usize(args, 0)))
        }
        ("kdj", Some(line @ ("k" | "d" | "j"))) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            let period_rsv = arg_usize(args, 0);
            let period_k = arg_usize(args, 1);
            match line {
                "k" => {
                    let init = arg_f64(args, 2);
                    f64col(ind::kdj_k(&high, &low, &close, period_rsv, period_k, init))
                }
                _ => {
                    let period_d = arg_usize(args, 2);
                    let init = arg_f64(args, 3);
                    let v = if line == "d" {
                        ind::kdj_d(&high, &low, &close, period_rsv, period_k, period_d, init)
                    } else {
                        ind::kdj_j(&high, &low, &close, period_rsv, period_k, period_d, init)
                    };
                    f64col(v)
                }
            }
        }

        ("rsi", _) => f64col(ind::rsi_pass_with(&close(0)?, arg_usize(args, 0), ops.all_bounded(), &mut ())),
        ("bbi", _) => f64col(ind::bbi(
            &close(0)?,
            arg_usize(args, 0),
            arg_usize(args, 1),
            arg_usize(args, 2),
            arg_usize(args, 3),
            ops.origin(),
        )),

        ("tr", _) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            f64col(ind::tr_with(&high, &low, &close, ops.clean()))
        }
        ("atr", _) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            f64col(ind::atr_with(&high, &low, &close, arg_usize(args, 0), ops.all_bounded()))
        }

        ("llv", _) => f64col(ind::llv(
            &ops.f64(0, "low")?,
            arg_usize(args, 0),
        )),
        ("hhv", _) | ("donchian", Some("upper")) => {
            let high = ops.f64(0, "high")?;
            let finite = ops.known_input_fact().is_some_and(|fact| fact != volas_core::missing::InputFact::NonFinite);
            f64col(ind::hhv_with(&high, arg_usize(args, 0), finite))
        }

        ("donchian", None) | ("midprice", _) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            f64col(ind::midprice_with(&high, &low, arg_usize(args, 0), ops.all_bounded()))
        }
        ("donchian", Some("lower")) => f64col(ind::llv(
            &ops.f64(0, "low")?,
            arg_usize(args, 0),
        )),

        ("midpoint", _) => {
            let values = close(0)?;
            f64col(ind::midprice_with(&values, &values, arg_usize(args, 0), ops.all_bounded()))
        }

        ("hv", _) => {
            let close = ops.f64(0, "close")?;
            f64col(ind::hv(&close, arg_usize(args, 0), hv_annualization(args), ops.origin()))
        }

        ("increase", _) => boolcol(ind::increase(
            &close(0)?,
            arg_usize(args, 0),
            arg_i64(args, 1) as i32,
        )),
        ("style", Some(sub @ ("bullish" | "bearish"))) => {
            let style = match sub {
                "bullish" => ind::Style::Bullish,
                "bearish" => ind::Style::Bearish,
                _ => unreachable!("style color sub-command is validated by command_spec"), // LCOV_EXCL_LINE
            };
            let open = ops.f64(0, "open")?;
            let close = ops.f64(1, "close")?;
            boolcol(ind::style(style, &open, &close))
        }
        // Candlestick patterns: style.<pattern> / cdl.<pattern>. Output f64 -100/0/100
        // (engulfing may also emit ±80). A few take an optional `penetration` ratio.
        // One registry lookup (was a `.is_some()` guard + a `.unwrap()` body = two
        // 61-arm matches per candle exec). `bullish`/`bearish` are handled above, and
        // the pattern is validated before dispatch, so an unknown name is unreachable.
        ("style", Some(pat)) => {
            let open = ops.f64(0, "open")?;
            let high = ops.f64(1, "high")?;
            let low = ops.f64(2, "low")?;
            let close = ops.f64(3, "close")?;
            let entry = ind::candle_pattern_with_input_fact(pat, ops.input_fact_with_floor());
            let (pattern, _) = match entry {
                Some(p) => p,
                None => unreachable!("candle pattern validated by command_spec"), // LCOV_EXCL_LINE
            };
            let v = match pattern {
                ind::CandlePattern::Plain(f) => f(&open, &high, &low, &close, ops.origin()),
                ind::CandlePattern::Penetration { f, .. } => {
                    f(&open, &high, &low, &close, arg_f64(args, 0), ops.origin())
                }
            };
            f64col(v)
        }
        ("repeat", _) => boolcol(ind::repeat(
            &ops.bool(0)?,
            arg_usize(args, 0),
        )),
        ("change", _) => f64col(ind::change(&close(0)?, arg_usize(args, 0))),

        (name @ ("mom" | "roc" | "rocp" | "rocr" | "rocr100"), _) => {
            let close = close(0)?;
            let p = arg_usize(args, 0);
            let family = ind::Momentum::of(name).expect("matched momentum family");
            // The two lagged slices cover the column only while they touch or
            // overlap. Then one reusable proof avoids checking both terms per row.
            let fact = if family == ind::Momentum::Rocr100 {
                None
            } else if p <= close.len() / 2 {
                ops.input_fact()
            } else {
                ops.known_input_fact()
            };
            if family == ind::Momentum::Rocp && fact.is_some_and(|f| f.is_bounded()) {
                return f64col(ind::rocp_bounded(&close, p));
            }
            let complete = fact.is_some_and(|f| f != volas_core::missing::InputFact::NonFinite);
            f64col(family.series_with(&close, p, complete))
        },

        ("willr", _) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            f64col(ind::willr_with(
                &high,
                &low,
                &close,
                arg_usize(args, 0),
                ops.input_fact_with_floor() == Some(volas_core::missing::InputFact::WithinBand),
            ))
        }
        ("cmo", _) => f64col(ind::cmo_with(&close(0)?, arg_usize(args, 0), ops.all_bounded())),
        ("mfi", _) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            let volume = ops.f64(3, "volume")?;
            f64col(ind::mfi_pass_with(
                &high,
                &low,
                &close,
                &volume,
                arg_usize(args, 0),
                ops.origin(),
                ops.known_input_fact(),
                &mut (),
            ))
        }
        ("ultosc", _) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            f64col(ind::ultosc_pass_with(
                [&high, &low, &close],
                [arg_usize(args, 0), arg_usize(args, 1), arg_usize(args, 2)],
                ops.origin(),
                ops.known_input_fact().is_some_and(|fact| fact.is_bounded()),
                &mut (),
            ))
        }
        // Stochastic family: raw %K (NaN warm-up) then matype-MA smoothing stages.
        ("stoch", Some(line @ ("k" | "d"))) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            let fastk_period = arg_usize(args, 0);
            let slowk_period = arg_usize(args, 1);
            let slowk_matype = arg_usize(args, 2);
            let slowd_period = arg_usize(args, 3);
            let slowd_matype = arg_usize(args, 4);
            if line == "d"
                && fastk_period == 5
                && slowk_period == 3
                && slowk_matype == 0
                && slowd_period == 3
                && slowd_matype == 0
            {
                let out = match ops.frame().storage() {
                    Some(workspace) => ind::try_stoch_d_default_sma::<2>(
                        &high, &low, &close, ops.all_bounded(), workspace, 0,
                    )?,
                    None => ind::stoch_d_default_sma(&high, &low, &close, ops.all_bounded()),
                };
                if let Some(out) = out {
                    return f64col(out);
                }
            }
            let fastk = match ops.frame().storage() {
                Some(workspace) => ind::try_stoch_fastk_with(&high, &low, &close, fastk_period, ops.all_bounded(), workspace, 0)?,
                None => ind::stoch_fastk_with(&high, &low, &close, fastk_period, ops.all_bounded()),
            };
            let slowk = ma_typed(&fastk, slowk_period, slowk_matype, false, ops.origin());
            if line == "k" {
                f64col(slowk)
            } else {
                f64col(ma_typed(&slowk, slowd_period, slowd_matype, false, ops.origin()))
            }
        }
        ("stochf", Some(line @ ("k" | "d"))) => {
            let high = ops.f64(0, "high")?;
            let low = ops.f64(1, "low")?;
            let close = ops.f64(2, "close")?;
            let fastk_period = arg_usize(args, 0);
            let fastd_period = arg_usize(args, 1);
            let fastd_matype = arg_usize(args, 2);
            if line == "d" && fastk_period == 5 && fastd_period == 3 && fastd_matype == 0 {
                let out = match ops.frame().storage() {
                    Some(workspace) => ind::try_stoch_d_default_sma::<1>(
                        &high, &low, &close, ops.all_bounded(), workspace, 0,
                    )?,
                    None => ind::stochf_d_default_sma(&high, &low, &close, ops.all_bounded()),
                };
                if let Some(out) = out {
                    return f64col(out);
                }
            }
            let fastk = match ops.frame().storage() {
                Some(workspace) => ind::try_stoch_fastk_with(&high, &low, &close, fastk_period, ops.all_bounded(), workspace, 0)?,
                None => ind::stoch_fastk_with(&high, &low, &close, fastk_period, ops.all_bounded()),
            };
            if line == "k" {
                f64col(fastk)
            } else {
                f64col(ma_typed(&fastk, fastd_period, fastd_matype, false, ops.origin()))
            }
        }
        ("stochrsi", Some(line @ ("k" | "d"))) => {
            let close = close(0)?;
            let bounded = ops.all_bounded();
            let rsi_period = arg_usize(args, 0);
            let fastk_period = arg_usize(args, 1);
            let fastd_period = arg_usize(args, 2);
            // the type the generic MA runs (the identity at period 1 runs as the SMA)
            let fastd_matype = ind::generic_ma_type(fastd_period, arg_usize(args, 3));
            let workspace = ops.frame().storage();
            let rsi = volas_compute::pass::ValueSink::run(workspace, |sink| {
                Ok(ind::rsi_pass_with(&close, rsi_period, bounded, sink))
            })?;
            let resident = rsi.capacity() as u128 * 8;
            if line == "d" && rsi_period == 14 && fastk_period == 5 && fastd_period == 3 && fastd_matype == 0 {
                if let Some(workspace) = workspace {
                    workspace.check(rsi.len(), resident + rsi.len() as u128 * 8)?;
                }
                if let Some(out) = ind::stochrsi_d_default_from_rsi(&rsi) {
                    return f64col(out);
                }
            }
            let fastk = match workspace {
                Some(workspace) => ind::try_stochrsi_from_rsi(&rsi, fastk_period, workspace, resident)?,
                None => ind::stochrsi_from_rsi(&rsi, fastk_period),
            };
            drop(rsi);
            if line == "k" {
                f64col(fastk)
            } else {
                f64col(ma_typed(&fastk, fastd_period, fastd_matype, false, ops.origin()))
            }
        }

        _ => super::cycle::dispatch(ops, name, sub, args),
    }
}

#[cfg(test)]
#[test]
fn stochastic_lines_can_evaluate_with_a_standalone_operand_frame() {
    let frame = DataFrame::new(
        vec!["high".into(), "low".into(), "close".into()],
        vec![Column::f64(vec![3.0; 9]), Column::f64(vec![1.0; 9]), Column::f64(vec![2.0; 9])],
        None,
    ).unwrap();
    for (expression, warmup) in [("stoch.d", 8), ("stochf.d", 6), ("stoch.k:2,1", 1), ("stochf.k:2", 1)] {
        // Constant centered prices yield 50 through default fused smoothing or raw K.
        let ast = crate::parse(expression).unwrap();
        let values = evaluate_node((&frame).into(), ast.node()).unwrap();
        let values = values.as_f64().unwrap();
        assert!(values[..warmup].iter().all(|value| value.is_nan()), "{expression}");
        assert!(values[warmup..].iter().all(|&value| value == 50.0), "{expression}");
    }
}

#[cfg(test)]
#[test]
fn stochastic_rsi_can_evaluate_with_a_standalone_operand_frame() {
    let frame = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0, 3.0, 2.0])], None).unwrap();
    let ast = crate::parse("stochrsi.k:1,2").unwrap();
    let values = evaluate_node((&frame).into(), ast.node()).unwrap();
    let values = values.as_f64().unwrap();
    assert!(values[..2].iter().all(|value| value.is_nan()));
    // Period-one RSI runs from 100 on the rise to 0 on the fall.
    assert_eq!(values[2], 0.0);
}

#[cfg(test)]
#[test]
fn default_stochastic_rsi_d_refuses_output_when_only_rsi_fits() {
    use crate::exec_resume::plan::test_workspace;

    let data = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0])], None).unwrap();
    let ast = crate::parse("stochrsi.d").unwrap();
    let frame = crate::operands::Frame::from(&data);
    let short = frame.with_storage(Some(test_workspace(size_of::<f64>())));
    assert!(matches!(evaluate_node(short, ast.node()), Err(VolasError::Memory(message))
        if message == "cannot reserve 1 test directive workspace"));
    let exact = frame.with_storage(Some(test_workspace(2 * size_of::<f64>())));
    let values = evaluate_node(exact, ast.node()).unwrap();
    assert_eq!(values.len(), 1);
    assert!(values.as_f64().unwrap()[0].is_nan());
}

#[cfg(test)]
#[test]
fn default_stochastic_rsi_d_warms_up_in_a_standalone_frame() {
    let data = DataFrame::new(vec!["close".into()], vec![Column::f64(vec![2.0])], None).unwrap();
    let ast = crate::parse("stochrsi.d").unwrap();
    let values = evaluate_node((&data).into(), ast.node()).unwrap();
    assert_eq!(values.len(), 1);
    assert!(values.as_f64().unwrap()[0].is_nan());
}
