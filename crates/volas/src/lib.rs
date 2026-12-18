// The crate-level documentation is the README, so docs.rs and crates.io show one
// source. Its `rust` code blocks are compiled + run as doctests by `cargo test`.
#![doc = include_str!("../README.md")]

#[cfg(doctest)]
#[doc = include_str!("../README.zh-CN.md")]
mod chinese_readme {}

pub use volas_core::{
    ArithOp, BinOp, Bitmap, BitmapView, BoolOp, BoolReduction, BudgetScope, Buffer, CastTarget,
    CellKey, CellReplacement, CellWrite, ClipBound, CmpOp, Column, ColumnExport, ColumnView,
    CombineOp, DType, DataFrame, DatetimeField, DatetimeName, DatetimePredicate, DuplicateKeep,
    Element, FloatFacts, FloatNaNMode, Index, IndexKind, IntBound, Label, MembershipInput,
    MembershipValue, MemoryBudget, MemoryFailure, NanPolicy, NumericSlice, Operand,
    PeriodGranularity, PeriodRows, PhysicalRow, Placement, QuantileMethod, RangeLabels, RankMethod,
    Reduction, ReductionOptions, Replacement, Result, RowGroups, Scalar, Series, SliceBound,
    SliceMode, SortOptions, StagedCellWrites, StrBuffer, Tz, UnaryOp, Validity, VolasError,
    ZoneRules,
};
pub use volas_core::materialization::{AdmittedWorkspace, MemoryReport};
pub use volas_compute::{Clock, IndicatorOptions};
pub use volas_core::datetime::{Civil, EpochUnit, Rounding};
pub use volas_core::index::{RowStride, SharedIndex};
pub use volas_core::missing::{CellFact, InputFact};
pub use volas_core::tz::TzCursor;
pub use volas_directive::LiveFrame;
pub use volas_io::{
    frame_to_csv_string, read_csv, read_csv_path_in, read_csv_reader_in, write_csv, write_csv_in,
    write_csv_path, write_csv_path_in, CsvIndexOptions, CsvIndexSelector, CsvReadSelection,
    DateParse, FloatFormat, IoError, ReadCsvOptions, WriteCsvOptions,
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
        pub use volas_compute::indicators::*;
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
