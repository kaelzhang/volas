use super::*;
use crate::column_kernel::batch::{evaluate, evaluate_admitted, evaluate_with_support_admitted};

fn finite_composition(
    composition: Option<raw::FiniteComposition>, inputs: &[&Column], origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    let composition = composition.ok_or_else(|| VolasError::Value("invalid finite average periods".into()))?;
    IndicatorCodec::new(IndicatorKernel::FiniteComposition(composition), options)?.column(inputs, PhysicalRow(origin), budget)
}

pub fn accbands_lower(
    high: &Column, low: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([high, low], warmup(period), origin, options, &budget.ar7_budget(), |[high, low], workspace| {
        raw::accbands_band_pass(high, low, period, false, false, workspace)
    })
}
pub fn accbands_upper(
    high: &Column, low: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([high, low], warmup(period), origin, options, &budget.ar7_budget(), |[high, low], workspace| {
        raw::accbands_band_pass(high, low, period, true, false, workspace)
    })
}
#[allow(clippy::too_many_arguments)]
pub fn alma(
    close: &Column, period: usize, offset: f64, sigma: f64, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(period)?;
    require_finite(&[offset, sigma])?;
    evaluate([close], warmup(period), origin, options, &budget.ar7_budget(), |[close], workspace| {
        raw::alma_in(close, period, offset, sigma, workspace)
    })
}
pub fn aroon_down(
    high: &Column, low: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(period)?;
    crate::column_kernel::batch::evaluate_admitted([high, low], period, origin, options, &budget.ar7_budget(), |[high, low], workspace| {
        raw::aroon_down_in(high, low, period, workspace)
    })
}
pub fn aroon_up(
    high: &Column, low: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(period)?;
    crate::column_kernel::batch::evaluate_admitted([high, low], period, origin, options, &budget.ar7_budget(), |[high, low], workspace| {
        raw::aroon_up_in(high, low, period, workspace)
    })
}
pub fn aroonosc(
    high: &Column, low: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([high, low], period, origin, options, &budget.ar7_budget(), |[high, low], workspace| {
        raw::aroonosc_in(high, low, period, workspace)
    })
}
pub fn asi(
    open: &Column, high: &Column, low: &Column, close: &Column, t: f64,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::AccumulativeSwing { limit: t }, options)?
        .column(&[open, high, low, close], PhysicalRow(0), budget)
}
pub fn atr(
    high: &Column, low: &Column, close: &Column, period: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    volatility([high, low, close], raw::VolatilityCodec::atr(period), options, budget)
}
#[allow(clippy::too_many_arguments)]
pub fn bbi(
    close: &Column, a: usize, b: usize, c: usize, d: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    finite_composition(raw::FiniteComposition::bbi([a, b, c, d]), &[close], origin, options, budget)
}
/// Rolling beta of `x` against `y` over `period`.
///
/// `origin` is part of the input contract: it gives the absolute row index of row 0 and
/// sets the block-anchor shift phase. Passing the true `origin` keeps batch, resume, and
/// bounded slices bit-identical. An incorrect origin can change the resulting bits.
pub fn beta(
    x: &Column, y: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    use crate::column_kernel::batch::{Layout, evaluate_with_layout};

    validate_period(period)?;
    evaluate_with_layout([x, y], period, None, origin, options, &budget.ar7_budget(), |[x, y], workspace, layout| {
        match layout {
            Layout::Positions(rows) => raw::beta_pass(x, y, period, origin.saturating_add(rows.start), workspace),
            Layout::Selected(positions) => raw::beta_selected_pass(x, y, period, origin, positions, workspace),
        }
    })
}
pub fn brar_ar(
    open: &Column, high: &Column, low: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(n)?;
    crate::column_kernel::batch::evaluate_admitted([open, high, low], warmup(n), origin, options, &budget.ar7_budget(), |[open, high, low], workspace| {
        raw::brar_ar_in(open, high, low, n, workspace)
    })
}
pub fn brar_br(
    high: &Column, low: &Column, close: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(n)?;
    let support = [(0, n - 1)];
    let close_support = [(1, n)];
    crate::column_kernel::batch::evaluate_with_support_admitted(
        [high, low, close], n, [support.as_slice(), support.as_slice(), close_support.as_slice()],
        origin, options, &budget.ar7_budget(), |[high, low, close], workspace| {
            raw::brar_br_in(high, low, close, n, workspace)
        },
    )
}
pub fn cci(
    high: &Column, low: &Column, close: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([high, low, close], warmup(period), origin, options, &budget.ar7_budget(), |[high, low, close], workspace| {
        raw::cci_pass(high, low, close, period, workspace)
    })
}
pub fn chop(
    high: &Column, low: &Column, close: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(n)?;
    let support = [(0, n - 1)];
    let close_support = [(1, n)];
    crate::column_kernel::batch::evaluate_with_support(
        [high, low, close], n, [support.as_slice(), support.as_slice(), close_support.as_slice()],
        origin, options, &budget.ar7_budget(), |[high, low, close], workspace| {
            raw::chop_in(high, low, close, n, None, workspace)
        },
    )
}
#[allow(clippy::too_many_arguments)]
pub fn cmf(
    high: &Column, low: &Column, close: &Column, volume: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(n)?;
    evaluate([high, low, close, volume], warmup(n), origin, options, &budget.ar7_budget(),
        |[high, low, close, volume], workspace| {
            raw::cmf_pass(high, low, close, volume, n, workspace)
        })
}
pub fn cog(
    close: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::CenterOfGravity { period }, options)?.column(&[close], PhysicalRow(origin), budget)
}
pub fn coppock(
    close: &Column, w: usize, roc_long: usize, roc_short: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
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
    crate::column_kernel::batch::evaluate_with_support_admitted([close], lookback, [lags.as_slice()], origin, options, &budget.ar7_budget(),
        |[close], workspace| {
            raw::coppock_pass(close, w, roc_long, roc_short, workspace)
        })
}
pub fn correl(
    x: &Column, y: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Correlation { period }, options)?.column(&[x, y], PhysicalRow(origin), budget)
}
pub fn crsi(
    close: &Column, rsi_len: usize, streak_len: usize, rank_len: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    let kernel = IndicatorKernel::ConnorsRsi { rsi_len, streak_len, rank_len };
    IndicatorCodec::new(kernel, options)?.column(&[close], PhysicalRow(0), budget)
}
pub fn dema(
    data: &Column, period: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    generic_ma(data, period, 3, 0, options, budget)
}
pub fn dkx(
    open: &Column, high: &Column, low: &Column, close: &Column, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    finite_composition(raw::FiniteComposition::dkx(None), &[open, high, low, close], origin, options, budget)
}
#[allow(clippy::too_many_arguments)]
pub fn dkx_ma(
    open: &Column, high: &Column, low: &Column, close: &Column, m: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    finite_composition(raw::FiniteComposition::dkx(Some(m)), &[open, high, low, close], origin, options, budget)
}
pub fn dpo(
    close: &Column, n: usize, origin: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::DetrendedPrice { period: n }, options)?.column(&[close], PhysicalRow(origin), budget)
}
pub fn efi(
    close: &Column, volume: &Column, n: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::ElderForce { period: n }, options)?.column(&[close, volume], PhysicalRow(0), budget)
}
pub fn emv(
    high: &Column, low: &Column, volume: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::EaseOfMovement { period: n }, options)?
        .column(&[high, low, volume], PhysicalRow(origin), budget)
}
pub fn hma(
    close: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    finite_composition(raw::FiniteComposition::hma(period), &[close], origin, options, budget)
}
pub fn hv(
    close: &Column, period: usize, annualization: f64, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::HistoricalVolatility { period, annualization }, options)?
        .column(&[close], PhysicalRow(origin), budget)
}
#[allow(clippy::too_many_arguments)]
pub fn iii(
    high: &Column, low: &Column, close: &Column, volume: &Column, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    crate::column_kernel::batch::evaluate_admitted([high, low, close, volume], 0, origin, options, &budget.ar7_budget(), |[high, low, close, volume], workspace| {
        raw::iii_in(high, low, close, volume, workspace)
    })
}
pub fn imi(
    open: &Column, close: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([open, close], warmup(period), origin, options, &budget.ar7_budget(), |[open, close], workspace| {
        raw::imi_pass(open, close, period, origin, workspace)
    })
}
pub fn kst(
    close: &Column, origin: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    evaluate_admitted([close], 44, origin, options, &budget.ar7_budget(), |[close], workspace| {
        raw::kst_pass(close, workspace)
    })
}

macro_rules! regression {
    ($name:ident, $line:ident) => {
        /// Rolling linear regression projection over `period`.
        ///
        /// `origin` gives the absolute row index of row 0 for continuation coordinates.
        /// The fit over a given window is independent of its absolute position.
        pub fn $name(
            data: &Column, period: usize, origin: usize,
            options: IndicatorOptions, budget: &mut impl BudgetArg,
        ) -> Result<Column> {
            let kernel = IndicatorKernel::LinearRegression { period, line: LinregLine::$line };
            IndicatorCodec::new(kernel, options)?.column(&[data], PhysicalRow(origin), budget)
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
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    macd_with_signal(close, fast, slow, signal, true, options, budget)
}

pub fn macd_signal(
    close: &Column, fast: usize, slow: usize, signal: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    macd_with_signal(close, fast, slow, signal, false, options, budget)
}

fn macd_with_signal(
    close: &Column, fast: usize, slow: usize, signal: usize, histogram: bool,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    macd_column(close, fast, slow, Some(signal), histogram, options, budget)
}

pub fn mass_index(
    high: &Column, low: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::MassIndex { period: n }, options)?.column(&[high, low], PhysicalRow(origin), budget)
}
pub fn maxindex(
    data: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::ExtremeIndex { period, maximum: true }, options)?.column(&[data], PhysicalRow(origin), budget)
}
#[allow(clippy::too_many_arguments)]
pub fn mfi(
    high: &Column, low: &Column, close: &Column, volume: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::MoneyFlowIndex { period }, options)?
        .column(&[high, low, close, volume], PhysicalRow(origin), budget)
}
#[allow(clippy::too_many_arguments)]
pub fn mike(
    high: &Column, low: &Column, close: &Column, n: usize, line: MikeLine, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(n)?;
    if high.len() != close.len() || low.len() != close.len() {
        return Err(VolasError::Shape("MIKE operand lengths differ".into()));
    }
    for col in [high, low, close] {
        col.require_numeric()?;
    }
    let span = [(0, warmup(n))];
    let current = [(0, 0)];
    match line {
        MikeLine::StrongR | MikeLine::StrongS => {
            crate::validate_f64_inputs_in_range(&[close], 0..close.len(), origin)?;
            evaluate_admitted([high, low], warmup(n), origin, options, &budget.ar7_budget(), |[high, low], workspace| {
                raw::mike_in(high, low, high, n, line, false, workspace)
            })
        }
        _ => {
            let high_lags = if matches!(line, MikeLine::WeakR) { &current } else { &span };
            let low_lags = if matches!(line, MikeLine::WeakS) { &current } else { &span };
            evaluate_with_support_admitted([high, low, close], warmup(n), [high_lags, low_lags, &current], origin, options,
                &budget.ar7_budget(), |[high, low, close], workspace| {
                    raw::mike_in(high, low, close, n, line, false, workspace)
                })
        }
    }
}
pub fn minindex(
    data: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::ExtremeIndex { period, maximum: false }, options)?.column(&[data], PhysicalRow(origin), budget)
}
pub fn natr(
    high: &Column, low: &Column, close: &Column, period: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    volatility([high, low, close], raw::VolatilityCodec::natr(period), options, budget)
}
pub fn psy(
    close: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(n)?;
    evaluate([close], n, origin, options, &budget.ar7_budget(), |[close], workspace| {
        raw::psy_in(close, n, false, workspace)
    })
}
pub fn rci(
    close: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(period)?;
    evaluate([close], warmup(period), origin, options, &budget.ar7_budget(), |[close], workspace| {
        raw::rci_in(close, period, workspace)
    })
}
#[allow(clippy::too_many_arguments)]
pub fn relative_vigor(
    open: &Column, high: &Column, low: &Column, close: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(n)?;
    evaluate([open, high, low, close], n.saturating_add(2), origin, options, &budget.ar7_budget(),
        |[open, high, low, close], workspace| {
            raw::relative_vigor_pass(open, high, low, close, n, workspace)
        })
}
#[allow(clippy::too_many_arguments)]
pub fn relative_vigor_signal(
    open: &Column, high: &Column, low: &Column, close: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(n)?;
    evaluate([open, high, low, close], n.saturating_add(5), origin, options, &budget.ar7_budget(),
        |[open, high, low, close], workspace| {
            raw::relative_vigor_signal_pass(open, high, low, close, n, workspace)
        })
}
pub fn sar(
    high: &Column, low: &Column, acceleration: f64, maximum: f64,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Sar { acceleration, maximum }, options)?
        .column(&[high, low], PhysicalRow(0), budget)
}
#[allow(clippy::too_many_arguments)]
pub fn sarext(
    high: &Column, low: &Column, start_value: f64, offset_on_reverse: f64,
    accel_init_long: f64, accel_long: f64, accel_max_long: f64,
    accel_init_short: f64, accel_short: f64, accel_max_short: f64,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    let kernel = IndicatorKernel::SarExt {
        start_value, offset_on_reverse,
        long: [accel_init_long, accel_long, accel_max_long],
        short: [accel_init_short, accel_short, accel_max_short],
    };
    IndicatorCodec::new(kernel, options)?.column(&[high, low], PhysicalRow(0), budget)
}
pub fn stddev(
    data: &Column, period: usize, nbdev: f64, origin: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::StandardDeviation { period, multiplier: nbdev }, options)?.column(&[data], PhysicalRow(origin), budget)
}
#[allow(clippy::too_many_arguments)]
pub fn supertrend(
    high: &Column, low: &Column, close: &Column, period: usize, mult: f64, want_direction: bool,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    volatility([high, low, close], raw::VolatilityCodec::supertrend(period, mult, want_direction), options, budget)
}
pub fn swma(
    close: &Column, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    evaluate_admitted([close], 3, origin, options, &budget.ar7_budget(), |[close], workspace| {
        raw::swma_in(close, false, workspace)
    })
}
pub fn tema(
    data: &Column, period: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    generic_ma(data, period, 4, 0, options, budget)
}
pub fn trima(
    data: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    generic_ma(data, period, 5, origin, options, budget)
}
pub fn trix(close: &Column, period: usize, options: IndicatorOptions, budget: &mut impl BudgetArg) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Trix { period }, options)?.column(&[close], PhysicalRow(0), budget)
}

pub fn tsi(
    close: &Column, long: usize, short: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Tsi { long, short }, options)?.column(&[close], PhysicalRow(0), budget)
}
pub fn ttm_squeeze_momentum(
    high: &Column, low: &Column, close: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(
        IndicatorKernel::TtmSqueeze { period: n, bb_mult: 2.0, kc_mult: 1.5, on: false },
        options,
    )?
    .column(&[high, low, close], PhysicalRow(origin), budget)
}
#[allow(clippy::too_many_arguments)]
pub fn ttm_squeeze_on(
    high: &Column, low: &Column, close: &Column, n: usize, bb_mult: f64, kc_mult: f64, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(
        IndicatorKernel::TtmSqueeze { period: n, bb_mult, kc_mult, on: true },
        options,
    )?
    .column(&[high, low, close], PhysicalRow(origin), budget)
}
#[allow(clippy::too_many_arguments)]
pub fn ultosc(
    high: &Column, low: &Column, close: &Column, p1: usize, p2: usize, p3: usize,
    origin: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::UltimateOscillator { periods: [p1, p2, p3] }, options)?
        .column(&[high, low, close], PhysicalRow(origin), budget)
}
#[allow(clippy::too_many_arguments)]
pub fn vortex(
    high: &Column, low: &Column, close: &Column, n: usize, plus: bool, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(n)?;
    let high_support = [(0, if plus { n - 1 } else { n })];
    let low_support = [(0, if plus { n } else { n - 1 })];
    let close_support = [(1, n)];
    crate::column_kernel::batch::evaluate_with_support_admitted(
        [high, low, close], n,
        [high_support.as_slice(), low_support.as_slice(), close_support.as_slice()],
        origin, options, &budget.ar7_budget(), |[high, low, close], workspace| {
            raw::vortex_in([high, low, close], n, plus, false, workspace)
        },
    )
}
pub fn vr(
    close: &Column, volume: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::VolumeRatio { period: n }, options)?
        .column(&[close, volume], PhysicalRow(origin), budget)
}
pub fn vwma(
    close: &Column, volume: &Column, period: usize, origin: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::VolumeWeightedAverage { period }, options)?.column(&[close, volume], PhysicalRow(origin), budget)
}
pub fn willr(
    high: &Column, low: &Column, close: &Column, period: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::WilliamsR { period }, options)?.column(&[high, low, close], PhysicalRow(0), budget)
}
pub fn wma(
    data: &Column, period: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    generic_ma(data, period, 2, origin, options, budget)
}
#[allow(clippy::too_many_arguments)]
pub fn wvad(
    open: &Column, high: &Column, low: &Column, close: &Column, volume: &Column, n: usize, origin: usize,
    options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(n)?;
    evaluate([open, high, low, close, volume], warmup(n), origin, options, &budget.ar7_budget(),
        |[open, high, low, close, volume], workspace| {
            raw::wvad_pass(open, high, low, close, volume, n, workspace)
        })
}

fn volatility(
    inputs: [&Column; 3], codec: raw::VolatilityCodec, options: IndicatorOptions, budget: &mut impl BudgetArg,
) -> Result<Column> {
    use crate::resume::{IndicatorCodec, IndicatorKernel};
    IndicatorCodec::new(IndicatorKernel::Volatility(codec), options)?.column(&inputs, PhysicalRow(0), budget)
}
