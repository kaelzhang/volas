// The crate-level documentation is the README, so docs.rs and crates.io show one
// source. Its `rust` code blocks are compiled + run as doctests by `cargo test`.
#![doc = include_str!("../README.md")]

#[cfg(doctest)]
#[doc = include_str!("../README.zh-CN.md")]
mod chinese_readme {}

pub use volas_core::{
    Clock, Column, ColumnView, DType, DataFrame, FloatNaNMode, Index, IndexKind, IndicatorOptions,
    Label, MemoryBudget, NanPolicy, Placement, QuantileInterpolation, RankMethod, Reduction,
    ReductionOptions, Replacement, Result, RowGroups, Scalar, Series, SliceBound, SortOptions, Tz,
    Validity, VolasError,
};
pub use volas_io::{read_csv, ReadCsvOptions};
pub use volas_time::TimeFrame;

/// The directive engine: parse a directive string (e.g. `"ma:20"`, `"macd.signal"`,
/// `"close > open"`) into an [`Ast`](volas_directive::Ast), then [`execute`](directive::execute) it
/// against a [`DataFrame`] to get a [`Column`].
pub mod directive {
    pub use volas_directive::{execute, lookback::lookback, parse, stringify, Ast, Op};
}

/// Technical indicators and numeric windows over checked columns.
/// Options control valid NaN handling and the clock used across missing rows.
pub mod compute {
    /// Technical indicators governed by [`crate::IndicatorOptions`].
    pub mod indicators {
        pub use volas_compute::indicators::{
            BollLine, CdpLine, IchimokuLine, KdjLine, LinregLine, MikeLine, Momentum, PivotLine,
            Style, accbands_lower, accbands_middle, accbands_upper, ad, adosc, adx, adxr, alma,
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
            mfi_complete, midpoint, midprice, mike, minindex, minus_di, minus_dm, mom,
            mom_complete, natr, nvi, obv, pivot, pivot_points, plus_di, plus_dm, psy, pvi, pvt,
            rci, relative_vigor, relative_vigor_signal, roc, rocp, rocp_bounded, rocp_complete,
            rocr, rocr100, rsi, rsv, sar, sarext, smma, stddev, stoch_fastk, stoch_momentum,
            stoch_momentum_signal, stochrsi_d_default_from_rsi, stochrsi_d_default_sma,
            stochrsi_d_sma, stochrsi_fastk, stochrsi_from_rsi, sum, supertrend, swma, t3, tema, tr,
            tr_complete, trima, trix, tsf, tsi, ttm_squeeze_momentum, ttm_squeeze_on, typprice,
            ultosc, var, vortex, vr, vwma, wad, wclprice, willr, wma, wvad,
        };

        /// Compute the rolling high with an optional finite-input fast-path hint.
        /// The column's validity and values determine whether the fast path is available.
        pub use volas_compute::indicators::hhv_with;
    }

    /// Column primitives for moving averages, extrema and differences.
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
            edge_positions, ewm_corr, ewm_cov, ewm_mean, ewm_std, ewm_sum, ewm_var, kurt, max,
            mean, median, min, mode, nunique, quantile, rank, sem, skew, std, sum, validate_alpha,
            validate_quantile, validate_rank, validate_window, var,
        };
    }
}

/// Time-frame cumulation (OHLCV resampling): aggregate finer bars into a coarser
/// [`TimeFrame`].
pub mod time {
    pub use volas_time::{
        aggregate_period, cumulate, Agg, AggSpec, AggSpecSnapshot, Cumulator, OpenPeriod,
        RawFineInput, TimeFrame,
    };
}

/// Checked values cannot be assembled through raw storage variants.
///
/// ```compile_fail,E0603
/// use volas::{Column, Validity};
/// let _ = Column {
///     data: volas_core::column::ColumnData::I64(
///         vec![1].into(), Validity::from_valid_iter(2, [true, false]).unwrap()
///     ),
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
/// let commit = DataFrame::commit_prepared_rows;
/// let _ = (commit, &mut dst, &src);
/// ```
mod write_admission_examples {}

/// A folded row needs the target-bound proof returned by checked admission.
///
/// ```compile_fail
/// use volas::{Column, DataFrame};
/// let mut dst = DataFrame::new(vec!["x".into()], vec![Column::i64(vec![1])], None).unwrap();
/// let src = dst.clone();
/// dst.write_folded_row(&src, &[]).unwrap();
/// ```
mod folded_admission_examples {}

/// Raw cell-fold commits cannot bypass their checked target-bound admission.
///
/// ```compile_fail
/// use volas::Column;
/// let mut dst = Column::i64(vec![1]);
/// let src = Column::i64(vec![2]);
/// dst.combine_at(0, volas::time::Agg::Sum.as_combine_op(), &src, 0).unwrap();
/// ```
mod cell_admission_examples {}

/// Running aggregate restarts also require their checked admission.
///
/// ```compile_fail,E0616
/// use volas::{Column, DataFrame, Index, IndexKind, TimeFrame, Tz};
/// use volas::time::{AggSpec, Cumulator};
/// let make_bar = |ts| DataFrame::new(vec!["close".into()], vec![Column::i64(vec![1])],
///     Some(Index::new(None, IndexKind::Datetime(vec![ts].into(), Tz::Utc)).unwrap())).unwrap();
/// let bar = make_bar(1);
/// let spec = AggSpec::ohlcv();
/// let (_, _, aggregate, _) = Cumulator::from_frame(&bar, TimeFrame::Min1, spec.clone()).unwrap().into_parts().unwrap();
/// let mut aggregate = aggregate.unwrap();
/// let mut restart = aggregate.check_restart(&make_bar(60_000_000_001), &spec).unwrap();
/// restart.current = bar;
/// restart.land();
/// ```
mod aggregate_admission_examples {}

/// Forming-row commits cannot be called without their checked position plan.
///
/// ```compile_fail,E0423
/// use volas_core::dataframe::FormingFold;
/// let _ = FormingFold;
/// ```
mod forming_admission_examples {}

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

/// Reduction admission freezes positions; a user iterator is not a proof.
///
/// ```compile_fail
/// use volas::{Column, time::Agg};
/// let mut dst = Column::i64(vec![0]);
/// let src = Column::i64(vec![1, 2]);
/// dst.check_reduction(0, Agg::Sum.as_combine_op(), &src, (0..2).map(|i| i)).unwrap().land().unwrap();
/// ```
///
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
