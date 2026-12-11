use super::*;
use crate::column_kernel::batch::evaluate;

fn raw_lines(rows: usize, simultaneous: u128) -> crate::raw::KernelWorkset {
    let mut workset = crate::raw::KernelWorkset::values(rows);
    workset.peak_bytes *= simultaneous;
    workset
}

fn finite_composition(
    composition: Option<raw::FiniteComposition>, inputs: &[&Column], origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let composition = composition.ok_or_else(|| VolasError::Value("invalid finite average periods".into()))?;
    IndicatorCodec::new(IndicatorKernel::FiniteComposition(composition), options)?.column(inputs, origin, budget)
}

pub fn accbands_lower(
    high: &Column, low: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([high, low], warmup(period), origin, options, budget, |[high, low], workspace| {
        workspace.check(high.len(), raw::accbands_workset(high.len()).peak_bytes)?;
        crate::pass::ValueSink::run(Some(workspace), |sink| {
            Ok(raw::accbands_band_pass(high, low, period, origin, false, false, sink))
        })
    })
}
pub fn accbands_upper(
    high: &Column, low: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([high, low], warmup(period), origin, options, budget, |[high, low], workspace| {
        workspace.check(high.len(), raw::accbands_workset(high.len()).peak_bytes)?;
        crate::pass::ValueSink::run(Some(workspace), |sink| {
            Ok(raw::accbands_band_pass(high, low, period, origin, true, false, sink))
        })
    })
}
#[allow(clippy::too_many_arguments)]
pub fn alma(
    close: &Column, period: usize, offset: f64, sigma: f64, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(period)?;
    require_finite(&[offset, sigma])?;
    evaluate([close], warmup(period), origin, options, budget, |[close], workspace| {
        let peak = crate::raw::KernelWorkset::with_scratch::<f64>(close.len(), period.min(close.len())).peak_bytes;
        workspace.check(close.len(), peak)?;
        raw::alma_with_workspace(close, period, offset, sigma, Some(&workspace))
    })
}
pub fn aroon_down(
    high: &Column, low: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([high, low], period, origin, options, budget, |[high, low], workspace| {
        let peak = crate::raw::KernelWorkset::with_scratch::<(f64, usize)>(
            low.len(), period.saturating_add(2).min(low.len()),
        ).peak_bytes;
        workspace.check(low.len(), peak)?;
        raw::aroon_down_in(high, low, period, &workspace)
    })
}
pub fn aroon_up(
    high: &Column, low: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([high, low], period, origin, options, budget, |[high, low], workspace| {
        let peak = crate::raw::KernelWorkset::with_scratch::<(f64, usize)>(
            high.len(), period.saturating_add(2).min(high.len()),
        ).peak_bytes;
        workspace.check(high.len(), peak)?;
        raw::aroon_up_in(high, low, period, &workspace)
    })
}
pub fn aroonosc(
    high: &Column, low: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([high, low], period, origin, options, budget, |[high, low], workspace| {
        let peak = crate::raw::KernelWorkset::with_scratch::<(f64, usize)>(
            high.len(), high.len().min(period.saturating_add(2)),
        ).peak_bytes;
        workspace.check(high.len(), peak)?;
        raw::aroonosc_in(high, low, period, &workspace)
    })
}
pub fn asi(
    open: &Column, high: &Column, low: &Column, close: &Column, t: f64,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::AccumulativeSwing { limit: t }, options)?
        .column(&[open, high, low, close], 0, budget)
}
pub fn atr(
    high: &Column, low: &Column, close: &Column, period: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    volatility([high, low, close], raw::VolatilityCodec::atr(period), options, budget)
}
#[allow(clippy::too_many_arguments)]
pub fn bbi(
    close: &Column, a: usize, b: usize, c: usize, d: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    finite_composition(raw::FiniteComposition::bbi([a, b, c, d]), &[close], origin, options, budget)
}
pub fn beta(
    x: &Column, y: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    use crate::column_kernel::batch::{Layout, evaluate_with_layout};

    validate_period(period)?;
    evaluate_with_layout([x, y], period, None, origin, options, budget, |[x, y], workspace, layout| {
        let peak = crate::raw::KernelWorkset::with_scratch::<(f64, f64)>(x.len(), period.min(x.len())).peak_bytes;
        workspace.check(x.len(), peak)?;
        crate::pass::ValueSink::run(Some(workspace), |sink| {
            Ok(match layout {
                Layout::Positions(rows) => raw::beta_pass(x, y, period, origin.saturating_add(rows.start), sink),
                Layout::Selected(positions) => raw::beta_selected_pass(x, y, period, origin, positions, sink),
            })
        })
    })
}
pub fn brar_ar(
    open: &Column, high: &Column, low: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(n)?;
    evaluate([open, high, low], warmup(n), origin, options, budget, |[open, high, low], workspace| {
        workspace.check(open.len(), raw_lines(open.len(), 4).peak_bytes)?;
        raw::brar_ar_with_workspace(open, high, low, n, origin, Some(&workspace))
    })
}
pub fn brar_br(
    high: &Column, low: &Column, close: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(n)?;
    let support = [(0, n - 1)];
    let close_support = [(1, n)];
    crate::column_kernel::batch::evaluate_with_support(
        [high, low, close], n, [support.as_slice(), support.as_slice(), close_support.as_slice()],
        origin, options, budget, |[high, low, close], workspace| {
            workspace.check(high.len(), raw_lines(high.len(), 4).peak_bytes)?;
            raw::brar_br_with_workspace(high, low, close, n, origin, Some(&workspace))
        },
    )
}
pub fn cci(
    high: &Column, low: &Column, close: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([high, low, close], warmup(period), origin, options, budget, |[high, low, close], workspace| {
        workspace.check(high.len(), raw::cci_workset(high.len(), period).peak_bytes)?;
        crate::pass::ValueSink::run(Some(workspace), |sink| {
            Ok(raw::cci_pass(high, low, close, period, origin, sink))
        })
    })
}
pub fn chop(
    high: &Column, low: &Column, close: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(n)?;
    let support = [(0, n - 1)];
    let close_support = [(1, n)];
    crate::column_kernel::batch::evaluate_with_support(
        [high, low, close], n, [support.as_slice(), support.as_slice(), close_support.as_slice()],
        origin, options, budget, |[high, low, close], workspace| {
            workspace.check(close.len(), raw_lines(close.len(), 6).peak_bytes)?;
            raw::chop_with_workspace(high, low, close, n, origin, None, Some(&workspace))
        },
    )
}
#[allow(clippy::too_many_arguments)]
pub fn cmf(
    high: &Column, low: &Column, close: &Column, volume: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(n)?;
    evaluate([high, low, close, volume], warmup(n), origin, options, budget,
        |[high, low, close, volume], workspace| {
            workspace.check(high.len(), raw::cmf_workset(high.len()).peak_bytes)?;
            crate::pass::ValueSink::run(Some(workspace), |sink| {
                Ok(raw::cmf_pass(high, low, close, volume, n, origin, sink))
            })
        })
}
pub fn cog(
    close: &Column, period: usize, _origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::CenterOfGravity { period }, options)?.column(&[close], _origin, budget)
}
pub fn coppock(
    close: &Column, w: usize, roc_long: usize, roc_short: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(w)?;
    validate_period(roc_long)?;
    validate_period(roc_short)?;
    let lookback = roc_long.max(roc_short).saturating_add(warmup(w));
    let lags = [
        (0, warmup(w)),
        (roc_long, roc_long.saturating_add(warmup(w))),
        (roc_short, roc_short.saturating_add(warmup(w))),
    ];
    crate::column_kernel::batch::evaluate_with_support([close], lookback, [lags.as_slice()], origin, options, budget,
        |[close], workspace| {
            workspace.check(close.len(), raw_lines(close.len(), 4).peak_bytes)?;
            crate::pass::ValueSink::run(Some(workspace), |sink| {
                Ok(raw::coppock_pass(close, w, roc_long, roc_short, origin, sink))
            })
        })
}
pub fn correl(
    x: &Column, y: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Correlation { period }, options)?.column(&[x, y], origin, budget)
}
pub fn crsi(
    close: &Column, rsi_len: usize, streak_len: usize, rank_len: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let kernel = IndicatorKernel::ConnorsRsi { rsi_len, streak_len, rank_len };
    IndicatorCodec::new(kernel, options)?.column(&[close], 0, budget)
}
pub fn dema(
    data: &Column, period: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    generic_ma(data, period, 3, 0, options, budget)
}
pub fn dkx(
    open: &Column, high: &Column, low: &Column, close: &Column, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    finite_composition(raw::FiniteComposition::dkx(None), &[open, high, low, close], origin, options, budget)
}
#[allow(clippy::too_many_arguments)]
pub fn dkx_ma(
    open: &Column, high: &Column, low: &Column, close: &Column, m: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    finite_composition(raw::FiniteComposition::dkx(Some(m)), &[open, high, low, close], origin, options, budget)
}
pub fn dpo(
    close: &Column, n: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::DetrendedPrice { period: n }, options)?.column(&[close], origin, budget)
}
pub fn efi(
    close: &Column, volume: &Column, n: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::ElderForce { period: n }, options)?.column(&[close, volume], 0, budget)
}
pub fn emv(
    high: &Column, low: &Column, volume: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::EaseOfMovement { period: n }, options)?
        .column(&[high, low, volume], origin, budget)
}
pub fn hma(
    close: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    finite_composition(raw::FiniteComposition::hma(period), &[close], origin, options, budget)
}
pub fn hv(
    close: &Column, period: usize, annualization: f64, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::HistoricalVolatility { period, annualization }, options)?
        .column(&[close], origin, budget)
}
#[allow(clippy::too_many_arguments)]
pub fn iii(
    high: &Column, low: &Column, close: &Column, volume: &Column, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    evaluate([high, low, close, volume], 0, origin, options, budget, |[high, low, close, volume], workspace| {
        workspace.check(close.len(), crate::raw::KernelWorkset::values(close.len()).peak_bytes)?;
        raw::iii_with_workspace(high, low, close, volume, Some(&workspace))
    })
}
pub fn imi(
    open: &Column, close: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([open, close], warmup(period), origin, options, budget, |[open, close], workspace| {
        workspace.check(close.len(), raw_lines(close.len(), 3).peak_bytes)?;
        crate::pass::ValueSink::run(Some(workspace), |sink| {
            Ok(raw::imi_pass(open, close, period, origin, sink))
        })
    })
}
pub fn kst(
    close: &Column, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    evaluate([close], 44, origin, options, budget, |[close], workspace| {
        workspace.check(close.len(), raw_lines(close.len(), 6).peak_bytes)?;
        crate::pass::ValueSink::run(Some(workspace), |sink| {
            Ok(raw::kst_pass(close, origin, sink))
        })
    })
}

macro_rules! regression {
    ($name:ident, $line:ident) => {
        pub fn $name(
            data: &Column, period: usize, origin: usize,
            options: IndicatorOptions, budget: &mut MemoryBudget,
        ) -> Result<Column> {
            let kernel = IndicatorKernel::LinearRegression { period, line: LinregLine::$line };
            IndicatorCodec::new(kernel, options)?.column(&[data], origin, budget)
        }
    };
}

regression!(linearreg, Value);
regression!(linearreg_angle, Angle);
regression!(linearreg_intercept, Intercept);
regression!(linearreg_slope, Slope);
regression!(tsf, Forecast);

pub fn macd_histogram(
    close: &Column, fast: usize, slow: usize, signal: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    macd_with_signal(close, fast, slow, signal, true, options, budget)
}

pub fn macd_signal(
    close: &Column, fast: usize, slow: usize, signal: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    macd_with_signal(close, fast, slow, signal, false, options, budget)
}

fn macd_with_signal(
    close: &Column, fast: usize, slow: usize, signal: usize, histogram: bool,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    macd_column(close, fast, slow, Some(signal), histogram, options, budget)
}

pub fn mass_index(
    high: &Column, low: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::MassIndex { period: n }, options)?.column(&[high, low], origin, budget)
}
pub fn maxindex(
    data: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::ExtremeIndex { period, maximum: true }, options)?.column(&[data], origin, budget)
}
#[allow(clippy::too_many_arguments)]
pub fn mfi(
    high: &Column, low: &Column, close: &Column, volume: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::MoneyFlowIndex { period }, options)?
        .column(&[high, low, close, volume], origin, budget)
}
#[allow(clippy::too_many_arguments)]
pub fn mike(
    high: &Column, low: &Column, close: &Column, n: usize, line: MikeLine, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    use crate::column_kernel::batch::evaluate_with_support;

    validate_period(n)?;
    if high.len() != close.len() || low.len() != close.len() {
        return Err(VolasError::Shape("MIKE operand lengths differ".into()));
    }
    let span = [(0, warmup(n))];
    let current = [(0, 0)];
    match line {
        MikeLine::StrongR | MikeLine::StrongS => {
            evaluate([high, low], warmup(n), origin, options, budget, |[high, low], workspace| {
                let len = high.len();
                let peak = (len as u128 * 24).max(len as u128 * 16 + len.min(n) as u128 * 16);
                workspace.check(len, peak)?;
                raw::mike_with_workspace(high, low, high, n, line, false, Some(&workspace))
            })
        }
        _ => {
            let high_lags = if matches!(line, MikeLine::WeakR) { &current } else { &span };
            let low_lags = if matches!(line, MikeLine::WeakS) { &current } else { &span };
            evaluate_with_support([high, low, close], warmup(n), [high_lags, low_lags, &current], origin, options,
                budget, |[high, low, close], workspace| {
                    let len = high.len();
                    let peak = if matches!(line, MikeLine::WeakR | MikeLine::WeakS) {
                        raw_lines(len, 2).peak_bytes
                    } else {
                        (len as u128 * 24).max(len as u128 * 16 + len.min(n) as u128 * 16)
                    };
                    workspace.check(len, peak)?;
                    raw::mike_with_workspace(high, low, close, n, line, false, Some(&workspace))
                })
        }
    }
}
pub fn minindex(
    data: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::ExtremeIndex { period, maximum: false }, options)?.column(&[data], origin, budget)
}
pub fn natr(
    high: &Column, low: &Column, close: &Column, period: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    volatility([high, low, close], raw::VolatilityCodec::natr(period), options, budget)
}
pub fn psy(
    close: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(n)?;
    evaluate([close], n, origin, options, budget, |[close], workspace| {
        workspace.check(close.len(), raw_lines(close.len(), 2).peak_bytes)?;
        raw::psy_with_workspace(close, n, origin, false, Some(&workspace))
    })
}
pub fn rci(
    close: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([close], warmup(period), origin, options, budget, |[close], workspace| {
        let peak = crate::raw::KernelWorkset::with_scratch::<(usize, f64, usize)>(
            close.len(), period.min(close.len()),
        ).peak_bytes;
        workspace.check(close.len(), peak)?;
        raw::rci_with_workspace(close, period, Some(&workspace))
    })
}
#[allow(clippy::too_many_arguments)]
pub fn relative_vigor(
    open: &Column, high: &Column, low: &Column, close: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(n)?;
    evaluate([open, high, low, close], n.saturating_add(2), origin, options, budget,
        |[open, high, low, close], workspace| {
            workspace.check(close.len(), raw_lines(close.len(), 7).peak_bytes)?;
            crate::pass::ValueSink::run(Some(workspace), |sink| {
                Ok(raw::relative_vigor_pass(open, high, low, close, n, origin, sink))
            })
        })
}
#[allow(clippy::too_many_arguments)]
pub fn relative_vigor_signal(
    open: &Column, high: &Column, low: &Column, close: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(n)?;
    evaluate([open, high, low, close], n.saturating_add(5), origin, options, budget,
        |[open, high, low, close], workspace| {
            workspace.check(close.len(), raw_lines(close.len(), 8).peak_bytes)?;
            crate::pass::ValueSink::run(Some(workspace), |sink| {
                Ok(raw::relative_vigor_signal_pass(open, high, low, close, n, origin, sink))
            })
        })
}
#[allow(clippy::too_many_arguments)]
pub fn rsv(
    high: &Column, low: &Column, close: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([high, low, close], warmup(period), origin, options, budget, |[high, low, close], workspace| {
        workspace.check(close.len(), raw_lines(close.len(), 4).peak_bytes)?;
        raw::rsv_with_workspace(high, low, close, period, Some(&workspace))
    })
}
pub fn sar(
    high: &Column, low: &Column, acceleration: f64, maximum: f64,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Sar { acceleration, maximum }, options)?
        .column(&[high, low], 0, budget)
}
#[allow(clippy::too_many_arguments)]
pub fn sarext(
    high: &Column, low: &Column, start_value: f64, offset_on_reverse: f64,
    accel_init_long: f64, accel_long: f64, accel_max_long: f64,
    accel_init_short: f64, accel_short: f64, accel_max_short: f64,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    let kernel = IndicatorKernel::SarExt {
        start_value, offset_on_reverse,
        long: [accel_init_long, accel_long, accel_max_long],
        short: [accel_init_short, accel_short, accel_max_short],
    };
    IndicatorCodec::new(kernel, options)?.column(&[high, low], 0, budget)
}
pub fn stddev(
    data: &Column, period: usize, nbdev: f64, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::StandardDeviation { period, multiplier: nbdev }, options)?.column(&[data], origin, budget)
}
#[allow(clippy::too_many_arguments)]
pub fn supertrend(
    high: &Column, low: &Column, close: &Column, period: usize, mult: f64, want_direction: bool,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    volatility([high, low, close], raw::VolatilityCodec::supertrend(period, mult, want_direction), options, budget)
}
pub fn swma(
    close: &Column, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    evaluate([close], 3, origin, options, budget, |[close], workspace| {
        workspace.check(close.len(), crate::raw::KernelWorkset::values(close.len()).peak_bytes)?;
        raw::swma_with_workspace(close, false, Some(&workspace))
    })
}
pub fn tema(
    data: &Column, period: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    generic_ma(data, period, 4, 0, options, budget)
}
pub fn trima(
    data: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    generic_ma(data, period, 5, origin, options, budget)
}
pub fn trix(close: &Column, period: usize, options: IndicatorOptions, budget: &mut MemoryBudget) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Trix { period }, options)?.column(&[close], 0, budget)
}

pub fn tsi(
    close: &Column, long: usize, short: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Tsi { long, short }, options)?.column(&[close], 0, budget)
}
pub fn ttm_squeeze_momentum(
    high: &Column, low: &Column, close: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    use crate::column_kernel::batch::{Layout, evaluate_with_layout};

    validate_period(n)?;
    evaluate_with_layout([high, low, close], warmup(n).saturating_mul(2), None, origin, options, budget,
        |bars, workspace, layout| {
            let len = bars[2].len();
            workspace.check(len, raw_lines(len, 8).peak_bytes)?;
            match layout {
                Layout::Positions(rows) => {
                    let [high, low, close] = bars;
                    raw::ttm_squeeze_momentum_with_workspace(
                        high, low, close, n, origin.saturating_add(rows.start), Some(&workspace),
                    )
                }
                Layout::Selected(positions) => {
                    raw::ttm_squeeze_momentum_selected_with_workspace(bars, n, origin, positions, Some(&workspace))
                }
            }
        })
}
#[allow(clippy::too_many_arguments)]
pub fn ttm_squeeze_on(
    high: &Column, low: &Column, close: &Column, n: usize, bb_mult: f64, kc_mult: f64, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    use crate::column_kernel::batch::{Layout, evaluate_with_layout};

    validate_period(n)?;
    require_finite(&[bb_mult, kc_mult])?;
    let hl = [(0, n - 1)];
    let cl = [(0, n)];
    evaluate_with_layout(
        [high, low, close], n, Some([hl.as_slice(), hl.as_slice(), cl.as_slice()]), origin, options, budget,
        |[high, low, close], workspace, layout| {
            workspace.check(close.len(), raw_lines(close.len(), 9).peak_bytes)?;
            match layout {
                Layout::Positions(rows) => raw::ttm_squeeze_on_with_workspace(
                    [high, low, close], n, [bb_mult, kc_mult], origin.saturating_add(rows.start), Some(&workspace),
                ),
                Layout::Selected(positions) => raw::ttm_squeeze_on_selected_with_workspace(
                    [high, low, close], n, [bb_mult, kc_mult], origin, positions, Some(&workspace),
                ),
            }
        },
    )
}
#[allow(clippy::too_many_arguments)]
pub fn ultosc(
    high: &Column, low: &Column, close: &Column, p1: usize, p2: usize, p3: usize,
    origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::UltimateOscillator { periods: [p1, p2, p3] }, options)?
        .column(&[high, low, close], origin, budget)
}
#[allow(clippy::too_many_arguments)]
pub fn vortex(
    high: &Column, low: &Column, close: &Column, n: usize, plus: bool, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(n)?;
    let high_support = [(0, if plus { n - 1 } else { n })];
    let low_support = [(0, if plus { n } else { n - 1 })];
    let close_support = [(1, n)];
    crate::column_kernel::batch::evaluate_with_support(
        [high, low, close], n,
        [high_support.as_slice(), low_support.as_slice(), close_support.as_slice()],
        origin, options, budget, |[high, low, close], workspace| {
            workspace.check(close.len(), raw_lines(close.len(), 8).peak_bytes)?;
            raw::vortex_with_workspace([high, low, close], n, plus, origin, false, Some(&workspace))
        },
    )
}
pub fn vr(
    close: &Column, volume: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::VolumeRatio { period: n }, options)?
        .column(&[close, volume], origin, budget)
}
pub fn vwma(
    close: &Column, volume: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::VolumeWeightedAverage { period }, options)?.column(&[close, volume], origin, budget)
}
pub fn willr(
    high: &Column, low: &Column, close: &Column, period: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::WilliamsR { period }, options)?.column(&[high, low, close], 0, budget)
}
pub fn wma(
    data: &Column, period: usize, _origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    generic_ma(data, period, 2, _origin, options, budget)
}
#[allow(clippy::too_many_arguments)]
pub fn wvad(
    open: &Column, high: &Column, low: &Column, close: &Column, volume: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    validate_period(n)?;
    evaluate([open, high, low, close, volume], warmup(n), origin, options, budget,
        |[open, high, low, close, volume], workspace| {
            workspace.check(close.len(), raw_lines(close.len(), 3).peak_bytes)?;
            crate::pass::ValueSink::run(Some(workspace), |sink| {
                Ok(raw::wvad_pass(open, high, low, close, volume, n, origin, sink))
            })
        })
}

fn volatility(
    inputs: [&Column; 3], codec: raw::VolatilityCodec, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    use crate::resume::{IndicatorCodec, IndicatorKernel};
    IndicatorCodec::new(IndicatorKernel::Volatility(codec), options)?.column(&inputs, 0, budget)
}
