// The crate-level documentation is the README, so docs.rs and crates.io show one
// source. Its `rust` code blocks are compiled + run as doctests by `cargo test`.
#![doc = include_str!("../README.md")]

#[cfg(doctest)]
#[doc = include_str!("../README.zh-CN.md")]
mod chinese_readme {}

pub use volas_core::{
    ArithOp, BinOp, Bitmap, BitmapView, BoolOp, BoolReduction, Buffer, CastTarget, CellKey,
    CellReplacement, CellWrite, ClipBound, CmpOp, Column, ColumnExport, ColumnView, CombineOp,
    DType, DataFrame, DatetimeField, DatetimeName, DatetimePredicate, DuplicateKeep, Element,
    FloatFacts, FloatNaNMode, Index, IndexKind, IntBound, Label, MembershipInput, MembershipValue,
    MemoryFailure, MemoryRefusalOrigin, NanPolicy, NumericSlice, Operand, PeriodGranularity,
    PeriodRows, PhysicalRow, Placement, QuantileMethod, RangeLabels, RankMethod, Reduction,
    ReductionOptions, Replacement, Result, RowGroups, Scalar, Series, SliceBound, SliceMode,
    SortOptions, StagedCellWrites, StrBuffer, Tz, UnaryOp, Validity, VolasError, ZoneRules,
};
pub use volas_core::budget::{
    HeldString, MemoryBudget, MemoryHold, MemoryReport, MemoryReservation,
};
pub use volas_compute::{Clock, IndicatorOptions};
pub use volas_core::datetime::{Civil, EpochUnit, Rounding};
pub use volas_core::index::{RowStride, SharedIndex};
pub use volas_core::missing::{CellFact, InputFact};
pub use volas_core::tz::TzCursor;
pub use volas_directive::LiveFrame;
pub use volas_io::{
    frame_to_csv_string, frame_to_csv_string_funded, read_csv, read_csv_path_in,
    read_csv_reader_in, write_csv, write_csv_in, write_csv_path, write_csv_path_in,
    CsvIndexOptions, CsvIndexSelector, CsvReadSelection, DateParse, FloatFormat, IoError,
    ReadCsvOptions, WriteCsvOptions,
};
pub use volas_time::TimeFrame;

/// The directive engine: parse a directive string (e.g. `"ma:20"`, `"macd.signal"`,
/// `"close > open"`) into an [`Ast`](volas_directive::Ast), then [`execute`](directive::execute) it
/// against a [`DataFrame`] to get a [`Column`].
pub mod directive {
    pub use volas_directive::{
        bind_dataframe, bind_live_frame, execute, execute_in,
        live::{
            AbsRow, BoundRejectionKind, ContinuationIndexKind, DeclarableConflict,
            DeclarableConflictKind, VisRow, VisibleView,
        },
        lookback::lookback, parse, stringify, Ast, BoundRejection, BoundedError, BoundedLookback,
        BoundedOptions, ContinuationBytes, ContinuationError, DirectiveError, FrameEdit,
        LiveConflict, Op, RefreshOutcome, Render, RowSelection, ServiceError,
    };
}

/// Checked rolling and EWM window statistics over columns.
/// Options control valid NaN handling and the clock used across missing rows.
pub mod compute {
    /// Technical indicators governed by [`crate::IndicatorOptions`].
    pub mod indicators {
        pub use volas_compute::indicators::{
            accbands_lower, accbands_upper, ad, adosc, alma, aroon_down, aroon_up, aroonosc, asi,
            atr, avgprice, bbi, bbw, beta, boll_lower, boll_upper, bop, brar_ar, brar_br, cci,
            cdl_2crows, cdl_3blackcrows, cdl_3inside, cdl_3linestrike, cdl_3outside,
            cdl_3starsinsouth, cdl_3whitesoldiers, cdl_abandonedbaby, cdl_advanceblock,
            cdl_belthold, cdl_breakaway, cdl_closingmarubozu, cdl_concealbabyswall,
            cdl_counterattack, cdl_darkcloudcover, cdl_doji, cdl_dojistar, cdl_dragonflydoji,
            cdl_engulfing, cdl_eveningdojistar, cdl_eveningstar, cdl_gapsidesidewhite,
            cdl_gravestonedoji, cdl_hammer, cdl_hangingman, cdl_harami, cdl_haramicross,
            cdl_highwave, cdl_hikkake, cdl_hikkakemod, cdl_homingpigeon, cdl_identical3crows,
            cdl_inneck, cdl_invertedhammer, cdl_kicking, cdl_kickingbylength, cdl_ladderbottom,
            cdl_longleggeddoji, cdl_longline, cdl_marubozu, cdl_matchinglow, cdl_mathold,
            cdl_morningdojistar, cdl_morningstar, cdl_onneck, cdl_piercing, cdl_rickshawman,
            cdl_risefall3methods, cdl_separatinglines, cdl_shootingstar, cdl_shortline,
            cdl_spinningtop, cdl_stalledpattern, cdl_sticksandwich, cdl_takuri, cdl_tasukigap,
            cdl_thrusting, cdl_tristar, cdl_unique3river, cdl_upsidegap2crows,
            cdl_xsidegap3methods, cdp, cdp_from, change, chop, cmf, cmo, cog, coppock, correl,
            crsi, dema, dkx, dkx_ma, donchian, dpo, efi, emv, generic_ma, hhv, hhv_from, hma,
            ht_dcperiod, ht_dcphase, ht_phasor, ht_phasor_line, ht_sine, ht_trendline,
            ht_trendmode, hv, ichimoku, iii, imi, increase, increase_from, kama, kcw, kdj_d, kdj_j,
            kdj_k, keltner_band, kst, linearreg, linearreg_angle, linearreg_intercept,
            linearreg_slope, llv, llv_from, macd, macd_histogram, macd_signal, mama, mama_line,
            mass_index, maxindex, medprice, mfi, midpoint, midprice, mike, minindex, mom, natr,
            nvi, obv, pivot, pivot_points, pivot_points_from, psy, pvi, pvt, rci, relative_vigor,
            relative_vigor_signal, repeat, roc, rocp, rocr, rocr100, rsi, sar, sarext, stddev,
            stoch_fastk, stoch_momentum, stoch_momentum_signal, stochrsi_d_sma, stochrsi_fastk,
            stochrsi_from_rsi, sum, supertrend, swma, t3, tema, tr, trima, trix, tsf, tsi,
            ttm_squeeze_momentum, ttm_squeeze_on, typprice, ultosc, var, vortex, vr, vwma, wad,
            wclprice, willr, wma, wvad, BollLine, CdpLine, IchimokuLine, KdjLine, LinregLine,
            MikeLine, Momentum, PivotLine,
        };
    }

    /// Row-position windows with checked reduction and EWM options.
    pub mod window {
        pub use volas_compute::window::{
            EwmMetric, WindowMetric, WindowRequest, corr, count, cov, dev,
            ewm_corr, ewm_cov, ewm_mean, ewm_std, ewm_sum, ewm_var, kurt, max,
            mean, median, min, mode, nunique, quantile, rank, sem, skew, std, sum, validate_alpha,
            validate_rank, validate_window, var,
        };
        pub use volas_compute::{ObsCount, RowSpan, WindowSpan};
    }
}

/// Time-frame cumulation (OHLCV resampling): aggregate finer bars into a coarser
/// [`TimeFrame`].
pub mod time {
    pub use volas_time::{
        aggregate_period, cumulate, AggSpec, Cumulator, FoldOutcome, FormingBar,
        FormingEdit, FormingTransition, Span, TimeError,
    };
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
/// use volas::SharedIndex;
/// use volas::{Column, Index, Series};
/// let _ = Series { name: None, data: Column::i64(vec![1]),
///     index: SharedIndex::try_new(Index::new(None, volas::IndexKind::Range { start: 0, len: 2 }).unwrap()).unwrap() };
/// ```
///
/// The checked constructor reports the same mismatch as an error.
///
/// ```
/// use volas::SharedIndex;
/// use volas::{Column, Index, Series};
/// assert!(Series::new(None, Column::i64(vec![1]), SharedIndex::try_new(Index::new(None, volas::IndexKind::Range { start: 0, len: 2 }).unwrap()).unwrap()).is_err());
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
/// let mut budget = MemoryBudget::tracked();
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
