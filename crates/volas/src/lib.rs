// The crate-level documentation is the README, so docs.rs and crates.io show one
// source. Its `rust` code blocks are compiled + run as doctests by `cargo test`.
#![doc = include_str!("../README.md")]

#[cfg(doctest)]
#[doc = include_str!("../README.zh-CN.md")]
mod chinese_readme {}

pub use volas_core::{
    Buffer, Column, ColumnView, CombineOp, DType, DataFrame, FloatNaNMode, Index, IndexKind,
    MemoryBudget, NanPolicy, QuantileInterpolation, RankMethod, ReductionOptions, Result,
    RowGroups, Scalar, Series, StrBuffer, Tz, Validity, ValueConflict, VolasError,
};
#[doc(hidden)]
pub use volas_core::{
    AdmittedPlan, ArithOp, BinOp, Bitmap, BitmapView, BoolOp, BoolReduction, BudgetScope,
    CastTarget, CellKey, CellReplacement, CellWrite, CellWrites, ClipBound, CmpOp, ColumnExport,
    ColumnIdentity, ColumnOp, ColumnOpPlan, DatetimeField, DatetimeName, DatetimePredicate,
    DuplicateKeep, FloatFacts, FoldPlan, FrameSlicePlan, IntBound, Label, Lifetime, LosslessCast,
    MaterializationPlan, NumericSlice, Operand, PeriodGranularity, PeriodRows, Placement, PlanSlot,
    Reduction, Replacement, SliceBound, SliceMode, SortOptions, UnaryOp,
};
pub use volas_compute::{Clock, IndicatorOptions};
#[doc(hidden)]
pub use volas_core::datetime::{Civil, Rounding};
#[doc(hidden)]
pub use volas_core::index::RowStride;
#[doc(hidden)]
pub use volas_core::materialization::AdmittedWorkspace;
#[doc(hidden)]
pub use volas_core::missing::InputFact;
#[doc(hidden)]
pub use volas_core::tz::TzCursor;
#[doc(hidden)]
pub use volas_directive::live::{CachedColumn, ResolvedColumn};
pub use volas_directive::LiveFrame;
pub use volas_io::{
    read_csv, write_csv, write_csv_path, FloatFormat, ReadCsvOptions, WriteCsvOptions,
};
pub use volas_time::TimeFrame;

/// The directive engine: parse a directive string (e.g. `"ma:20"`, `"macd.signal"`,
/// `"close > open"`) into an [`Ast`](volas_directive::Ast), then [`execute`](directive::execute) it
/// against a [`DataFrame`] to get a [`Column`].
pub mod directive {
    pub use volas_directive::{
        execute, lookback::lookback, parse, stringify, Ast, LiveFrame,
    };
    #[doc(hidden)]
    pub use volas_directive::{
        bind_dataframe, bind_live_frame,
        live::{CachedColumn, ResolvedColumn},
        BoundedLookback, BoundedOptions, Op,
    };
}

/// Technical indicators and numeric windows over checked columns.
/// Options control valid NaN handling and the clock used across missing rows.
pub mod compute {
    /// Technical indicators governed by [`crate::IndicatorOptions`].
    #[doc(hidden)]
    pub mod indicators {
        pub use volas_compute::indicators::{
            BollLine, CdpLine, IchimokuLine, KdjLine, LinregLine, MikeLine, Momentum, PivotLine,
            accbands_lower, accbands_middle, accbands_upper, ad, adosc, adx, adxr, alma,
            aroon_down, aroon_up, aroonosc, asi, atr, avgprice, bbi, bbw, beta, boll, boll_lower,
            boll_upper, bop, brar_ar, brar_br, cci, cdl_2crows, cdl_3blackcrows, cdl_3inside,
            cdl_3linestrike, cdl_3outside, cdl_3starsinsouth, cdl_3whitesoldiers,
            cdl_abandonedbaby, cdl_advanceblock, cdl_belthold, cdl_breakaway, cdl_closingmarubozu,
            cdl_concealbabyswall, cdl_counterattack, cdl_darkcloudcover, cdl_doji, cdl_dojistar,
            cdl_dragonflydoji, cdl_engulfing, cdl_eveningdojistar, cdl_eveningstar,
            cdl_gapsidesidewhite, cdl_gravestonedoji, cdl_hammer, cdl_hangingman, cdl_harami,
            cdl_haramicross, cdl_highwave, cdl_hikkake, cdl_hikkakemod, cdl_homingpigeon,
            cdl_identical3crows, cdl_inneck, cdl_invertedhammer, cdl_kicking, cdl_kickingbylength,
            cdl_ladderbottom, cdl_longleggeddoji, cdl_longline, cdl_marubozu, cdl_matchinglow,
            cdl_mathold, cdl_morningdojistar, cdl_morningstar, cdl_onneck, cdl_piercing,
            cdl_rickshawman, cdl_risefall3methods, cdl_separatinglines, cdl_shootingstar,
            cdl_shortline, cdl_spinningtop, cdl_stalledpattern, cdl_sticksandwich, cdl_takuri,
            cdl_tasukigap, cdl_thrusting, cdl_tristar, cdl_unique3river, cdl_upsidegap2crows,
            cdl_xsidegap3methods, cdp, change, chop, cmf, cmo, cog, coppock, correl, crsi, dema,
            dkx, dkx_ma, donchian, dpo, dx, efi, ema, emv, generic_ma, hhv, hma,
            ht_dcperiod, ht_dcphase, ht_phasor, ht_phasor_line, ht_sine, ht_trendline,
            ht_trendmode, hv, ichimoku, iii, imi, kama, kcw, kdj_d, kdj_j, kdj_k, keltner_band,
            kst, linearreg, linearreg_angle, linearreg_intercept, linearreg_slope, llv, ma, macd,
            macd_histogram, macd_signal, mama, mama_line, mass_index, maxindex, medprice, mfi,
            midpoint, midprice, mike, minindex, minus_di, minus_dm, mom, natr, nvi, obv, pivot,
            pivot_points, plus_di, plus_dm, psy, pvi, pvt, rci, relative_vigor,
            relative_vigor_signal, roc, rocp, rocr, rocr100, rsi, rsv, sar, sarext, smma, stddev,
            stoch_fastk, stoch_momentum, stoch_momentum_signal, stochrsi_d_default_from_rsi,
            stochrsi_d_default_sma, stochrsi_d_sma, stochrsi_fastk, stochrsi_from_rsi, sum,
            supertrend, swma, t3, tema, tr, trima, trix, tsf, tsi, ttm_squeeze_momentum,
            ttm_squeeze_on, typprice, ultosc, var, vortex, vr, vwma, wad, wclprice, willr, wma,
            wvad,
        };
    }

    /// Column primitives for moving averages, extrema and differences.
    #[doc(hidden)]
    pub mod kernels {
        pub use volas_compute::kernels::{
            diff, ema_cascade, ema_diff_seeded, ema_seeded, ewma_with_init, rolling_max,
            rolling_max_min, rolling_mean_std, rolling_min, rolling_std, sma, wilder,
        };
    }

    /// Row-position windows with checked reduction and EWM options.
    pub mod window {
        pub use volas_compute::window::{
            EwmMetric, WindowError, WindowMetric, WindowRequest, corr, count, cov, dev,
            ewm_corr, ewm_cov, ewm_mean, ewm_std, ewm_sum, ewm_var, kurt, max,
            mean, median, min, mode, nunique, quantile, rank, sem, skew, std, sum, validate_alpha,
            validate_quantile, validate_rank, validate_window, var,
        };
    }
}

/// Time-frame cumulation (OHLCV resampling): aggregate finer bars into a coarser
/// [`TimeFrame`].
pub mod time {
    pub use volas_time::{
        aggregate_period, cumulate, Agg, AggSpec, Cumulator, FoldOutcome, FormingBar, Span,
        TimeFrame,
    };
    #[doc(hidden)]
    pub use volas_time::{AggSpecSnapshot, FormingBarSnapshot, RestoredOpenMeta};
}

/// Checked values cannot be assembled through raw storage variants.
///
/// ```compile_fail,E0603
/// use volas::{Column, Validity};
/// let _ = Column {
///     data: volas_core::column::ColumnValues::I64(vec![1].into()),
///     validity: Validity::from_valid_iter(2, [true, false]).unwrap(),
/// };
/// ```
///
/// Series structure is private, so a caller cannot bypass its length check.
///
/// ```compile_fail
/// use std::sync::Arc;
/// use volas::{Column, Index, Series};
/// let _ = Series { name: None, data: Column::i64(vec![1]),
///     index: Arc::new(Index::new(None, volas::IndexKind::Range { start: 0, len: 2 }).unwrap()) };
/// ```
///
/// The checked constructor reports the same mismatch as an error.
///
/// ```
/// use std::sync::Arc;
/// use volas::{Column, Index, Series};
/// assert!(Series::new(None, Column::i64(vec![1]), Arc::new(Index::new(None, volas::IndexKind::Range { start: 0, len: 2 }).unwrap())).is_err());
/// ```
mod invariant_examples {}

/// Raw append commits are not a published write path.
///
/// ```compile_fail,E0624
/// use volas::{Column, DataFrame};
/// let mut dst = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1])], None).unwrap();
/// let src = DataFrame::new(vec!["x".into()], vec![Column::str(vec!["bad".into()])], None).unwrap();
/// let commit = DataFrame::commit_rows;
/// let _ = (commit, &mut dst, &src);
/// ```
mod write_admission_examples {}

/// Raw cell-fold commits cannot bypass their checked target-bound admission.
///
/// ```compile_fail
/// use volas::Column;
/// let mut dst = Column::i64(vec![1]);
/// let src = Column::i64(vec![2]);
/// dst.combine_at(0, volas::time::Agg::Sum.as_combine_op(), &src, 0).unwrap();
/// ```
mod cell_admission_examples {}

/// Forming-bar state is private, so callers must use its checked fold and rollover methods.
///
/// ```compile_fail,E0616
/// use volas::{Column, DataFrame, Index, IndexKind, MemoryBudget, TimeFrame, Tz};
/// use volas::time::{AggSpec, FormingBar};
/// let bar = DataFrame::new(
///     vec!["close".into()],
///     vec![Column::i64(vec![1])],
///     Some(Index::new(None, IndexKind::Datetime(vec![1].into(), Tz::Utc)).unwrap()),
/// ).unwrap();
/// let mut budget = MemoryBudget::host_default();
/// let forming = FormingBar::from_bars(bar, TimeFrame::Min1, AggSpec::ohlcv(), &mut budget).unwrap();
/// let _ = forming.time_frame;
/// ```
mod aggregate_admission_examples {}

/// Admitted cell commits are private; standalone Column callers use checked writes.
///
/// ```compile_fail
/// use volas::Column;
/// let mut dst = Column::f64(vec![1.]);
/// let src = Column::f64(vec![2.]);
/// dst.set_last_from_admitted(0, &src, 0);
/// ```
///
/// ```compile_fail
/// use volas::Column;
/// let mut dst = Column::f64(vec![1.]);
/// dst.set_last_na_admitted(0);
/// ```
mod last_cell_admission_examples {}

/// Grouped construction cannot trust a user-supplied ExactSizeIterator.
///
/// ```compile_fail,E0308
/// use volas::{Column, RowGroups};
/// let src = Column::i64(vec![1]);
/// let _ = RowGroups::new([vec![0]].into_iter(), src.len()).unwrap();
/// ```
mod stable_selection_examples {}

/// Raw placeholder growth is internal to an admitted frame append.
///
/// ```compile_fail
/// use volas::Column;
/// let mut target = Column::i64(vec![1]);
/// target.append_na(usize::MAX);
/// ```
mod placeholder_admission_examples {}
