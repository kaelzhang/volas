//! Technical indicators over checked columns.

use volas_core::budget::BudgetArg;
use volas_core::{Column, PhysicalRow, Result, VolasError};
use crate::IndicatorOptions;

use crate::params::validate_period;
use crate::column_kernel::{batch, pointwise, technical};
use crate::raw::indicators as raw;
use crate::resume::{IndicatorCodec, IndicatorKernel};
use crate::window::WindowMetric;

mod candles_entry;
pub use candles_entry::*;
pub use raw::{
    BollLine, CdpLine, IchimokuLine, KdjLine, LinregLine, MikeLine, Momentum, PivotLine,
};

/// Upper Bollinger band. `origin` is the absolute row index of `close[0]`
/// and aligns the output and input diagnostics to the source series.
pub fn boll_upper(
    close: &Column,
    period: usize,
    times: f64,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    boll_band(
        close,
        period,
        times,
        BollLine::Upper,
        origin,
        options,
        budget,
    )
}

/// Lower Bollinger band. Supply the absolute row index of `close[0]` as `origin`.
pub fn boll_lower(
    close: &Column,
    period: usize,
    times: f64,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    boll_band(
        close,
        period,
        times,
        BollLine::Lower,
        origin,
        options,
        budget,
    )
}

/// Bollinger bandwidth. Supply the absolute row index of `close[0]` as `origin`.
pub fn bbw(
    close: &Column,
    period: usize,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    boll_band(close, period, 0.0, BollLine::Width, origin, options, budget)
}

fn boll_band(
    close: &Column,
    period: usize,
    times: f64,
    line: BollLine,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    use crate::resume::{IndicatorCodec, IndicatorKernel};
    IndicatorCodec::new(
        IndicatorKernel::Bollinger {
            period,
            times,
            line,
        },
        options,
    )?
    .column(&[close], PhysicalRow(origin), budget)
}

pub fn hhv(
    data: &Column,
    period: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    hhv_from(data, period, 0, options, budget)
}

pub fn hhv_from(
    data: &Column,
    period: usize,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(
        IndicatorKernel::WindowReduction { period, reduction: volas_core::Reduction::Max },
        options,
    )?.column(&[data], PhysicalRow(origin), budget)
}

pub fn llv(
    data: &Column,
    period: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    llv_from(data, period, 0, options, budget)
}

pub fn llv_from(
    data: &Column,
    period: usize,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(
        IndicatorKernel::WindowReduction { period, reduction: volas_core::Reduction::Min },
        options,
    )?.column(&[data], PhysicalRow(origin), budget)
}

pub fn midprice(
    high: &Column,
    low: &Column,
    period: usize,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    technical::project_pair(
        [high, low],
        period,
        1,
        [WindowMetric::Max, WindowMetric::Min],
        origin,
        options,
        &budget.ar7_budget(),
        volas_numeric::algebra::midpoint,
    )
}

pub fn midpoint(
    data: &Column,
    period: usize,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    technical::project_pair(
        [data],
        period,
        0,
        [WindowMetric::Max, WindowMetric::Min],
        origin,
        options,
        &budget.ar7_budget(),
        volas_numeric::algebra::midpoint,
    )
}

pub fn donchian(
    high: &Column,
    low: &Column,
    period: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    midprice(high, low, period, 0, options, budget)
}

pub fn sum(
    data: &Column,
    period: usize,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    technical::statistic(data, period, WindowMetric::Sum, origin, options, &budget.ar7_budget())
}

pub fn var(
    data: &Column,
    period: usize,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    technical::validate_origin(origin, data.len())?;
    technical::statistic(data, period, WindowMetric::Var(0), origin, options, &budget.ar7_budget())
}

pub fn macd(
    close: &Column,
    fast: usize,
    slow: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    macd_column(close, fast, slow, None, false, options, budget)
}

fn macd_column(
    close: &Column,
    fast: usize,
    slow: usize,
    signal: Option<usize>,
    histogram: bool,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    let (fast, slow) = (fast.min(slow), fast.max(slow));
    IndicatorCodec::new(
        IndicatorKernel::Macd {
            fast,
            slow,
            signal,
            histogram,
        },
        options,
    )?
    .column(&[close], PhysicalRow(0), budget)
}

fn moving_average(period: usize, matype: usize) -> Result<raw::MaStage> {
    validate_period(period)?;
    raw::MaStage::new(period, matype)
        .ok_or_else(|| VolasError::Value("unknown moving average type".into()))
}

pub fn rsi(
    close: &Column,
    period: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(
        IndicatorKernel::GainLoss(crate::resume::gain_loss::GainLossCodec::rsi(period)),
        options,
    )?
    .column(&[close], PhysicalRow(0), budget)
}

pub fn cmo(
    close: &Column,
    period: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(
        IndicatorKernel::GainLoss(crate::resume::gain_loss::GainLossCodec::cmo(period)),
        options,
    )?
    .column(&[close], PhysicalRow(0), budget)
}

pub fn t3(
    data: &Column,
    period: usize,
    vfactor: f64,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    validate_period(period)?;
    require_finite(&[vfactor])?;
    IndicatorCodec::new(IndicatorKernel::Tillson { period, vfactor }, options)?
        .column(&[data], PhysicalRow(0), budget)
}

pub fn kama(
    data: &Column,
    period: usize,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    generic_ma(data, period, 6, origin, options, budget)
}

fn hilbert_column(
    line: raw::HilbertLine,
    price: &Column,
    second: bool,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::Hilbert { line, second }, options)?
        .column(&[price], PhysicalRow(0), budget)
}

fn hilbert_pair(
    line: raw::HilbertLine,
    price: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<(Column, Column)> {
    IndicatorCodec::new(IndicatorKernel::Hilbert { line, second: true }, options)?;
    line.pair(price, options, &budget.ar7_budget())
}

pub fn mama(
    price: &Column,
    fast_limit: f64,
    slow_limit: f64,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<(Column, Column)> {
    hilbert_pair(raw::HilbertLine::Mama { fast_limit, slow_limit }, price, options, budget)
}

pub fn mama_line(
    price: &Column,
    fast_limit: f64,
    slow_limit: f64,
    want_fama: bool,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    hilbert_column(
        raw::HilbertLine::Mama { fast_limit, slow_limit },
        price,
        want_fama,
        options,
        budget,
    )
}

pub fn ht_dcperiod(
    price: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    hilbert_column(raw::HilbertLine::DcPeriod, price, false, options, budget)
}

pub fn ht_dcphase(
    price: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    hilbert_column(raw::HilbertLine::DcPhase, price, false, options, budget)
}

pub fn ht_phasor(
    price: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<(Column, Column)> {
    hilbert_pair(raw::HilbertLine::Phasor, price, options, budget)
}

pub fn ht_phasor_line(
    price: &Column,
    quadrature: bool,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    hilbert_column(raw::HilbertLine::Phasor, price, quadrature, options, budget)
}

pub fn ht_sine(
    price: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<(Column, Column)> {
    hilbert_pair(raw::HilbertLine::Sine, price, options, budget)
}

pub fn ht_trendline(
    price: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    hilbert_column(raw::HilbertLine::TrendLine, price, false, options, budget)
}

pub fn ht_trendmode(
    price: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    hilbert_column(raw::HilbertLine::TrendMode, price, false, options, budget)
}

fn cumulative_volume_column(
    kind: raw::CumulativeVolume,
    inputs: &[&Column],
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::CumulativeVolume(kind), options)?
        .column(inputs, PhysicalRow(0), budget)
}

pub fn ad(
    high: &Column,
    low: &Column,
    close: &Column,
    volume: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    cumulative_volume_column(raw::CumulativeVolume::Ad, &[high, low, close, volume], options, budget)
}

#[allow(clippy::too_many_arguments)]
pub fn adosc(
    high: &Column,
    low: &Column,
    close: &Column,
    volume: &Column,
    fast: usize,
    slow: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    cumulative_volume_column(
        raw::CumulativeVolume::AdOsc { fast, slow },
        &[high, low, close, volume],
        options,
        budget,
    )
}

pub fn obv(
    real: &Column,
    volume: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    cumulative_volume_column(raw::CumulativeVolume::Obv, &[real, volume], options, budget)
}

macro_rules! directional_entry {
    ($name:ident, $line:ident, $($input:ident),+) => {
        pub fn $name(
            $($input: &Column,)+ period: usize, options: IndicatorOptions, budget: &mut impl BudgetArg,
        ) -> Result<Column> {
            IndicatorCodec::new(
                IndicatorKernel::Directional { line: raw::DirectionalLine::$line, period },
                options,
            )?
            .column(&[$($input),+], PhysicalRow(0), budget)
        }
    };
}

directional_entry!(plus_dm, PlusMovement, high, low);
directional_entry!(minus_dm, MinusMovement, high, low);
directional_entry!(plus_di, PlusIndicator, high, low, close);
directional_entry!(minus_di, MinusIndicator, high, low, close);
directional_entry!(dx, Dx, high, low, close);
directional_entry!(adx, Adx, high, low, close);
directional_entry!(adxr, Adxr, high, low, close);

pub fn stoch_fastk(
    high: &Column,
    low: &Column,
    close: &Column,
    period: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(
        IndicatorKernel::Stochastic { period, stages: [None, None], rsi_period: None },
        options,
    )?
    .column(&[high, low, close], PhysicalRow(0), budget)
}

pub fn stoch_momentum(
    high: &Column,
    low: &Column,
    close: &Column,
    k: usize,
    d: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    stochastic_momentum([high, low, close], k, d, None, options, budget)
}

#[allow(clippy::too_many_arguments)]
pub fn stoch_momentum_signal(
    high: &Column,
    low: &Column,
    close: &Column,
    k: usize,
    d: usize,
    signal: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    stochastic_momentum([high, low, close], k, d, Some(signal), options, budget)
}

fn stochastic_momentum(
    inputs: [&Column; 3],
    k: usize,
    d: usize,
    signal: Option<usize>,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    let kernel = IndicatorKernel::StochasticMomentum {
        period: k,
        smoothing: d,
        signal,
    };
    IndicatorCodec::new(kernel, options)?.column(&inputs, PhysicalRow(0), budget)
}

pub fn stochrsi_from_rsi(
    rsi: &Column,
    fastk_period: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(
        IndicatorKernel::Stochastic {
            period: fastk_period,
            stages: [None, None],
            rsi_period: None,
        },
        options,
    )?
    .column(&[rsi, rsi, rsi], PhysicalRow(0), budget)
}

pub fn stochrsi_fastk(
    close: &Column,
    rsi_period: usize,
    fastk_period: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    stochrsi(close, rsi_period, fastk_period, None, 0, options, budget)
}

pub fn stochrsi_d_sma(
    close: &Column,
    rsi_period: usize,
    fastk_period: usize,
    fastd_period: usize,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    let stage = moving_average(fastd_period, 0)?;
    stochrsi(
        close,
        rsi_period,
        fastk_period,
        Some(stage),
        origin,
        options,
        budget,
    )
}

fn stochrsi(
    close: &Column,
    rsi_period: usize,
    fastk_period: usize,
    signal: Option<raw::MaStage>,
    origin: usize,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    let kernel = IndicatorKernel::Stochastic {
        period: fastk_period,
        stages: [signal, None],
        rsi_period: Some(rsi_period),
    };
    IndicatorCodec::new(kernel, options)?.column(&[close], PhysicalRow(origin), budget)
}

#[allow(clippy::too_many_arguments)]
pub fn keltner_band(
    close: &Column,
    high: &Column,
    low: &Column,
    ema_period: usize,
    atr_period: usize,
    mult: f64,
    upper: bool,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(
        IndicatorKernel::Volatility(raw::VolatilityCodec::keltner(ema_period, atr_period, mult, upper)),
        options,
    )?
    .column(&[high, low, close], PhysicalRow(0), budget)
}

#[allow(clippy::too_many_arguments)]
pub fn kcw(
    close: &Column,
    high: &Column,
    low: &Column,
    ema_period: usize,
    atr_period: usize,
    mult: f64,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(
        IndicatorKernel::Volatility(raw::VolatilityCodec::width(ema_period, atr_period, mult)),
        options,
    )?
    .column(&[high, low, close], PhysicalRow(0), budget)
}

pub fn avgprice(
    open: &Column,
    high: &Column,
    low: &Column,
    close: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::AveragePrice, options)?.column(
        &[open, high, low, close],
        PhysicalRow(0),
        budget,
    )
}

pub fn bop(
    open: &Column,
    high: &Column,
    low: &Column,
    close: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::BalanceOfPower, options)?.column(
        &[open, high, low, close],
        PhysicalRow(0),
        budget,
    )
}

pub fn medprice(
    high: &Column,
    low: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::MedianPrice, options)?.column(&[high, low], PhysicalRow(0), budget)
}

pub fn typprice(
    high: &Column,
    low: &Column,
    close: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::TypicalPrice, options)?.column(
        &[high, low, close],
        PhysicalRow(0),
        budget,
    )
}

pub fn wclprice(
    high: &Column,
    low: &Column,
    close: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    IndicatorCodec::new(IndicatorKernel::WeightedClosePrice, options)?.column(
        &[high, low, close],
        PhysicalRow(0),
        budget,
    )
}

fn require_finite(values: &[f64]) -> Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(VolasError::Value(
            "indicator parameters must be finite".into(),
        ));
    }
    Ok(())
}

fn warmup(period: usize) -> usize {
    period.saturating_sub(1)
}

mod batch_entries;
pub fn pvt(
    close: &Column,
    volume: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    cumulative_volume_column(raw::CumulativeVolume::Pvt, &[close, volume], options, budget)
}

pub fn nvi(
    close: &Column,
    volume: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    cumulative_volume_column(raw::CumulativeVolume::Nvi, &[close, volume], options, budget)
}

pub fn pvi(
    close: &Column,
    volume: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    cumulative_volume_column(raw::CumulativeVolume::Pvi, &[close, volume], options, budget)
}

pub fn wad(
    high: &Column,
    low: &Column,
    close: &Column,
    options: IndicatorOptions,
    budget: &mut impl BudgetArg,
) -> Result<Column> {
    cumulative_volume_column(raw::CumulativeVolume::Wad, &[high, low, close], options, budget)
}

pub use batch_entries::*;

pub(crate) mod row_entries;
pub use row_entries::*;

#[cfg(test)]
mod budget_admission_tests {
    use super::*;
    use volas_core::test_support::{
        ar7_capped_budget, assert_ar7_cap_bounded, assert_ar7_reclaimed,
    };
    use volas_core::MemoryRefusalOrigin;

    #[test]
    fn psy_refuses_budget_below_two_line_peak_and_admits_real_peak() {
        let n = 1024;
        let close = Column::f64((0..n).map(|i| 100.0 + (i as f64) * 0.25).collect());
        let opts = IndicatorOptions::default();
        // Real peak holds `up` + `out` (16*n = 16384).
        let mut under = ar7_capped_budget(14_000);
        let err = psy(&close, 12, 0, opts, &mut under).unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::ExplicitCap),
            "psy must refuse a budget between 1-line estimate and 2-line real peak: {err}"
        );
        assert_eq!(under.report().reserved_bytes, 0);
        assert!(under.report().refusal_count >= 1);

        let mut exact = ar7_capped_budget(18_000);
        let out = psy(&close, 12, 0, opts, &mut exact).unwrap();
        assert_eq!(out.len(), n);
        assert_ar7_cap_bounded(&exact);
        drop(out);
        assert_ar7_reclaimed(&exact, (16 * n) as u64);
    }

    #[test]
    fn candles_plain_refuses_budget_below_average_series_peak_and_admits_real_peak() {
        let n = 1024;
        let open = Column::f64((0..n).map(|i| 100.0 + (i as f64) * 0.1).collect());
        let high = Column::f64((0..n).map(|i| 102.0 + (i as f64) * 0.1).collect());
        let low = Column::f64((0..n).map(|i| 99.0 + (i as f64) * 0.1).collect());
        let close = Column::f64((0..n).map(|i| 101.0 + (i as f64) * 0.1).collect());
        let opts = IndicatorOptions::default();
        // `cdl_stalledpattern` holds `out` + 4 average series = 5 lines (40*n = 40960).
        let mut under = ar7_capped_budget(30_000);
        let err = cdl_stalledpattern(&open, &high, &low, &close, 0, opts, &mut under).unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::ExplicitCap),
            "candle pattern must refuse a budget between 1-line estimate and multi-series peak: {err}"
        );
        assert_eq!(under.report().reserved_bytes, 0);
        assert!(under.report().refusal_count >= 1);

        let mut exact = ar7_capped_budget(51_000);
        let out = cdl_stalledpattern(&open, &high, &low, &close, 0, opts, &mut exact).unwrap();
        assert_eq!(out.len(), n);
        assert_ar7_cap_bounded(&exact);
        drop(out);
        assert_ar7_reclaimed(&exact, (40 * n) as u64);
    }

    #[test]
    fn candles_wide_fallback_refuses_under_admitted_budget_and_admits_wide_peak() {
        let n = 1024;
        let open = Column::f64(vec![1e307; n]);
        let high = Column::f64(vec![1.01e307; n]);
        let low = Column::f64(vec![0.99e307; n]);
        let close = Column::f64(vec![1e307; n]);
        let opts = IndicatorOptions::default();
        // Wide fallback holds `out` (8*n) + 4 `Vec<Wide>` (64*n) + slice `reserved` (8*n)
        // + 1 `Vec<Wide>` mean (16*n) = 96*n = 98304.
        let mut under = ar7_capped_budget(50_000);
        let err = cdl_doji(&open, &high, &low, &close, 0, opts, &mut under).unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::ExplicitCap),
            "wide candle fallback must refuse a budget below its wide peak: {err}"
        );
        assert_eq!(under.report().reserved_bytes, 0);
        assert!(under.report().refusal_count >= 1);

        let mut exact = ar7_capped_budget(110_000);
        let out = cdl_doji(&open, &high, &low, &close, 0, opts, &mut exact).unwrap();
        assert_eq!(out.len(), n);
        assert_ar7_cap_bounded(&exact);
        drop(out);
        assert_ar7_reclaimed(&exact, (96 * n) as u64);
    }

    #[test]
    fn candles_doji_charges_output_column_once() {
        let n = 1024;
        let open = Column::f64((0..n).map(|i| 100.0 + (i as f64) * 0.1).collect());
        let high = Column::f64((0..n).map(|i| 102.0 + (i as f64) * 0.1).collect());
        let low = Column::f64((0..n).map(|i| 99.0 + (i as f64) * 0.1).collect());
        let close = Column::f64((0..n).map(|i| 101.0 + (i as f64) * 0.1).collect());
        let opts = IndicatorOptions::default();
        // `cdl_doji` holds `out` (8*n = 8192) + 1 average series (8*n = 8192) = 16384.
        let mut under = ar7_capped_budget(15_000);
        let err = cdl_doji(&open, &high, &low, &close, 0, opts, &mut under).unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(ref f) if f.origin == MemoryRefusalOrigin::ExplicitCap),
            "cdl_doji must still refuse budgets below its 2-column true peak: {err}"
        );
        assert_eq!(under.report().reserved_bytes, 0);
        assert!(under.report().refusal_count >= 1);

        let mut tight = ar7_capped_budget(18_000);
        let out = cdl_doji(&open, &high, &low, &close, 0, opts, &mut tight).unwrap();
        assert_eq!(out.len(), n);
        assert_ar7_cap_bounded(&tight);
        drop(out);
        assert_ar7_reclaimed(&tight, (16 * n) as u64);
    }
}
