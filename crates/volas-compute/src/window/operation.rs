//! Column window requests and the storage used by their kernels.

use crate::buf::{carve_vec_hold, drop_vec};
use crate::missing::{classify_row, validate_inputs_at, KernelClock, KernelRow};
use crate::{Clock, ObsCount, WindowSpan};
use volas_core::budget::{try_alloc_exact_vec, MemoryBudget, MemoryHold};
use volas_core::{
    Column, DType, DataFrame, NanPolicy, RankMethod, Reduction, ReductionOptions, Result,
    VolasError,
};
use volas_numeric::QuantileMethod;

use super::{EwmMetric, WindowError};

mod execute;
mod observation;
mod plan;
mod presence;

pub use plan::WindowPlan;

/// Statistic computed over each trailing or centered rolling window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WindowMetric {
    /// Count of valid (present) values in the window.
    Count,
    /// Number of distinct valid values in the window.
    Nunique,
    /// Sum of valid values in the window.
    Sum,
    /// Arithmetic mean of valid values in the window.
    Mean,
    /// Median of valid values in the window.
    Median,
    /// Mode (most frequent value) in the window.
    Mode,
    /// Minimum value in the window.
    Min,
    /// Maximum value in the window.
    Max,
    /// Sample skewness of valid values in the window.
    Skew,
    /// Sample excess kurtosis of valid values in the window.
    Kurt,
    /// Mean absolute deviation from the window mean.
    Dev,
    /// Variance with the given delta degrees of freedom (`ddof`).
    Var(usize),
    /// Standard deviation with the given delta degrees of freedom (`ddof`).
    Std(usize),
    /// Standard error of the mean with the given delta degrees of freedom (`ddof`).
    Sem(usize),
    /// Pairwise covariance with the given delta degrees of freedom (`ddof`).
    Cov(usize),
    /// Pairwise Pearson correlation.
    Corr,
    /// First valid value in the window.
    First,
    /// Last valid value in the window.
    Last,
    /// Empirical quantile at `q` in `[0, 1]` using `interpolation`.
    Quantile { q: f64, interpolation: QuantileMethod },
    /// Rank of the last row in the clipped window, published at the output label.
    Rank { method: RankMethod, ascending: bool, pct: bool },
}

/// Specification of a rolling, expanding, or exponentially weighted window computation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WindowRequest {
    /// Fixed-width or expanding trailing/centered window.
    Trailing {
        span: WindowSpan,
        min_periods: ObsCount,
        center: bool,
        metric: WindowMetric,
        options: ReductionOptions,
    },
    /// Exponentially weighted moving window parameterized by decay `alpha`.
    Ewm {
        alpha: f64,
        adjust: bool,
        clock: Clock,
        min_periods: ObsCount,
        metric: EwmMetric,
        nan_policy: NanPolicy,
    },
}

pub(super) fn span_rows(span: WindowSpan) -> usize {
    match span {
        WindowSpan::Fixed(rows) => rows.0,
        WindowSpan::Expanding => usize::MAX,
    }
}

impl WindowRequest {
    /// Structural working-set peak estimate in bytes for this window request.
    pub fn planned_bytes(&self, source: &Column, other: Option<&Column>) -> u128 {
        WindowPlan::plan_unchecked(*self, source, other).map_or(0, |plan| plan.planned_bytes())
    }

    /// Sequential structural working-set peak estimate in bytes for running this
    /// single-column window request across every column of `frame`.
    pub fn planned_frame_bytes(&self, frame: &DataFrame) -> Result<u128> {
        self.validate_parameters()?;
        let paired = match self {
            Self::Trailing { metric, .. } => metric.paired(),
            Self::Ewm { metric, .. } => metric.paired(),
        };
        if paired {
            return Err(VolasError::Value("a pairwise window requires two inputs".into()));
        }
        let width = frame.width();
        if width == 0 {
            return Ok(0);
        }
        let dir_bytes = (width as u128).saturating_mul(std::mem::size_of::<Column>() as u128);
        let mut retained = dir_bytes;
        let mut peak = dir_bytes;
        for col in frame.columns() {
            let plan = WindowPlan::build(self, col, None)?;
            peak = peak.max(retained.saturating_add(plan.planned_bytes()));
            retained = retained.saturating_add(plan.retained_bytes());
        }
        Ok(peak)
    }

    /// Execute this window request against `source` (and optional paired column `other`) within `budget`.
    ///
    /// # Errors
    ///
    /// Returns an error if parameters, operand shapes/dtypes, exact numeric conversions, or NaN
    /// policies fail, or if `budget` refuses an allocation.
    pub fn run(
        self,
        source: &Column,
        other: Option<&Column>,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        self.run_from(source, other, 0, budget)
    }

    /// Execute this window request starting at logical row `origin` within `budget`.
    ///
    /// # Errors
    ///
    /// Returns an error if parameters, operand shapes/dtypes, exact numeric conversions, or NaN
    /// policies fail, or if `budget` refuses an allocation.
    pub fn run_from(
        self,
        source: &Column,
        other: Option<&Column>,
        origin: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Column> {
        self.run_in_budget(source, other, origin, budget)
    }

    pub(super) fn run_in_budget(
        self,
        source: &Column,
        other: Option<&Column>,
        origin: usize,
        budget: &MemoryBudget,
    ) -> Result<Column> {
        self.validate_parameters()?;
        self.validate_operand_shapes(source, other)?;
        let role = "windowed column bytes";
        let (floor_peak, _) = WindowPlan::admission_floor_bytes(self, source, other)?;
        let mut res = budget.try_reserve(floor_peak, role)?;
        self.validate_operands(source, other, origin)?;
        let plan = WindowPlan::plan_unchecked(self, source, other)?;
        let full_peak = plan.planned_bytes();
        if full_peak > floor_peak {
            res.try_grow(full_peak - floor_peak, role)?;
        }
        res.free();
        let route = plan.into_route();
        let mut shared_spill = None;
        WindowPlan::execute_route(
            self,
            source,
            other,
            &route,
            &mut res,
            role,
            &mut shared_spill,
        )
    }

    /// Execute this single-column window request across every column of `frame` within `budget`.
    ///
    /// # Errors
    ///
    /// Returns an error if this request is pairwise, any column fails validation/execution, or
    /// `budget` refuses an allocation.
    pub fn run_frame(
        self,
        frame: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame> {
        self.validate_parameters()?;
        let paired = match self {
            Self::Trailing { metric, .. } => metric.paired(),
            Self::Ewm { metric, .. } => metric.paired(),
        };
        if paired {
            return Err(VolasError::Value("a pairwise window requires two inputs".into()));
        }
        let width = frame.width();
        if width == 0 {
            return frame.same_schema_funded(
                Vec::new(),
                MemoryHold::empty(),
                frame.index().clone(),
                budget,
            );
        }
        for source in frame.columns() {
            self.validate_operand_shapes(source, None)?;
        }
        let role = "windowed frame bytes";
        let dir_bytes = (width as u128).saturating_mul(std::mem::size_of::<Column>() as u128);
        let mut floor_retained = dir_bytes;
        let mut floor_peak = dir_bytes;
        for col in frame.columns() {
            let (col_peak, col_retained) = WindowPlan::admission_floor_bytes(self, col, None)?;
            floor_peak = floor_peak.max(floor_retained.saturating_add(col_peak));
            floor_retained = floor_retained.saturating_add(col_retained);
        }
        // Reserve at the frame boundary BEFORE touching column values or delegating
        // to per-column builders (M11 & M16(a)).
        let mut frame_res = budget.try_reserve(floor_peak, role)?;
        for source in frame.columns() {
            self.validate_operands(source, None, 0)?;
        }
        const INLINE_ROUTES: usize = 16;
        let mut cached_routes: [Option<plan::WindowRoute<'_>>; INLINE_ROUTES] =
            std::array::from_fn(|_| None);
        let mut full_retained = dir_bytes;
        let mut full_peak = dir_bytes;
        for (idx, col) in frame.columns().iter().enumerate() {
            let plan = WindowPlan::plan_unchecked(self, col, None)?;
            full_peak = full_peak.max(full_retained.saturating_add(plan.planned_bytes()));
            full_retained = full_retained.saturating_add(plan.retained_bytes());
            if let Some(slot) = cached_routes.get_mut(idx) {
                *slot = Some(plan.into_route());
            }
        }
        if full_peak > floor_peak {
            frame_res.try_grow(full_peak - floor_peak, role)?;
        }
        frame_res.free();

        let mut columns = try_alloc_exact_vec::<Column>(width, &mut frame_res, role)?;
        let mut shared_spill = None;
        for (idx, col) in frame.columns().iter().enumerate() {
            let route = match cached_routes.get_mut(idx).and_then(Option::take) {
                Some(route) => route,
                None => WindowPlan::resolve_route(self, col, None),
            };
            match WindowPlan::execute_route(
                self,
                col,
                None,
                &route,
                &mut frame_res,
                role,
                &mut shared_spill,
            ) {
                Ok(out) => columns.push(out),
                Err(err) => {
                    drop(shared_spill);
                    drop_vec(columns, &mut frame_res);
                    return Err(err);
                }
            }
        }
        drop(shared_spill);
        let cols_hold = carve_vec_hold(&columns, &mut frame_res, role)?;
        drop(frame_res);
        frame.same_schema_funded(columns, cols_hold, frame.index().clone(), budget)
    }

    /// Single owner of the compacted column dtype for observation-clock trailing windows.
    /// `Sum` preserves `I64`, `I32`, and `F32`; `Min` and `Max` preserve `I64`.
    pub(crate) fn compact_dtype(self, dtype: DType) -> DType {
        match (self, dtype) {
            (
                Self::Trailing {
                    metric: WindowMetric::Sum,
                    ..
                },
                DType::I64 | DType::I32 | DType::F32,
            ) => dtype,
            (
                Self::Trailing {
                    metric: WindowMetric::Min | WindowMetric::Max,
                    ..
                },
                DType::I64,
            ) => DType::I64,
            _ => DType::F64,
        }
    }

    pub(crate) fn validate_operand_shapes(
        self,
        source: &Column,
        other: Option<&Column>,
    ) -> Result<()> {
        let (paired, requires_numeric) = match self {
            Self::Trailing {
                metric: WindowMetric::First | WindowMetric::Last,
                ..
            } => (false, false),
            Self::Trailing { metric, .. } => (metric.paired(), true),
            Self::Ewm { metric, .. } => (metric.paired(), true),
        };
        if requires_numeric {
            require_numeric_dtype(source.dtype())?;
        }
        if paired {
            let Some(right) = other else {
                return Err(VolasError::Value("a pairwise window requires two inputs".into()));
            };
            if requires_numeric {
                require_numeric_dtype(right.dtype())?;
            }
            if source.len() != right.len() {
                return Err(WindowError::Shape.into());
            }
        }
        if let Self::Trailing { span, center, .. } = self {
            let window = span_rows(span);
            let forward = forward_padding(source.len(), window, center);
            super::params::padded_len(source.len(), forward)?;
        }
        Ok(())
    }

    pub(crate) fn validate_operands(
        self,
        source: &Column,
        other: Option<&Column>,
        origin: usize,
    ) -> Result<()> {
        let (paired, clock, policy) = match self {
            Self::Trailing {
                metric: WindowMetric::Count,
                ..
            } => return source.require_numeric(),
            Self::Trailing {
                metric: WindowMetric::Rank { .. },
                span,
                ..
            } => (
                false,
                KernelClock::Window { span: span_rows(span) },
                self.effective_nan_policy(),
            ),
            Self::Trailing {
                metric: WindowMetric::First | WindowMetric::Last,
                options,
                ..
            } => {
                if options.nan_policy == NanPolicy::Raise {
                    if let Some(row) = (0..source.len()).find(|&row| {
                        classify_row(&[source], row, options.nan_policy) == KernelRow::NaN
                    }) {
                        return Err(crate::missing::nan_input_error_at_row(
                            origin.saturating_add(row),
                        ));
                    }
                }
                return Ok(());
            }
            Self::Trailing { .. } if self.compact_dtype(source.dtype()) == DType::I64 => {
                return Ok(());
            }
            Self::Trailing {
                span,
                metric,
                options,
                ..
            } => (
                metric.paired(),
                KernelClock::Window { span: span_rows(span) },
                options.nan_policy,
            ),
            Self::Ewm {
                metric, nan_policy, ..
            } => (metric.paired(), KernelClock::Recursive, nan_policy),
        };
        if paired {
            let Some(right) = other else {
                return Err(VolasError::Value("a pairwise window requires two inputs".into()));
            };
            validate_inputs_at(&[source, right], &(0..source.len()), origin, clock, policy)?;
        } else {
            validate_inputs_at(&[source], &(0..source.len()), origin, clock, policy)?;
        }
        Ok(())
    }

    pub(super) fn validate_parameters(self) -> Result<()> {
        match self {
            Self::Trailing {
                span,
                min_periods,
                metric,
                ..
            } => metric.validate(span, min_periods),
            Self::Ewm {
                alpha,
                adjust,
                metric,
                ..
            } => {
                if !adjust && matches!(metric, EwmMetric::Sum) {
                    return Err(VolasError::Value(
                        "ewm sum does not support adjust=False".into(),
                    ));
                }
                super::validate_alpha(alpha)
            }
        }
    }

    pub(super) fn can_borrow_statistic(self, source: &Column) -> bool {
        source.dtype() == DType::F64
            && matches!(
                self,
                Self::Trailing {
                    center: false,
                    metric: WindowMetric::Var(_)
                        | WindowMetric::Std(_)
                        | WindowMetric::Sem(_)
                        | WindowMetric::Skew
                        | WindowMetric::Kurt,
                    ..
                }
            )
    }

    pub(super) fn borrowed_statistic_input(self, source: &Column) -> Option<&[f64]> {
        self.can_borrow_statistic(source)
            .then(|| crate::missing::dense_f64(source))
            .flatten()
    }
}

fn require_numeric_dtype(dtype: DType) -> Result<()> {
    if dtype.is_numeric() || dtype == DType::Bool {
        Ok(())
    } else {
        Err(VolasError::DType(format!(
            "window input must be numeric, got {dtype}"
        )))
    }
}

pub(super) fn forward_padding(rows: usize, window: usize, center: bool) -> usize {
    if center {
        (window - window / 2 - 1).min(rows)
    } else {
        0
    }
}

impl WindowMetric {
    pub(crate) fn validate(self, span: WindowSpan, min_periods: ObsCount) -> Result<()> {
        super::params::validate_span(span, min_periods)?;
        match self {
            Self::Quantile { q, .. } => super::validate_quantile(q),
            Self::Rank { method, .. } => super::validate_rank(method),
            _ => Ok(()),
        }
    }

    pub(crate) fn paired(self) -> bool {
        matches!(self, Self::Cov(_) | Self::Corr)
    }

    pub(super) fn reduction(self) -> Option<Reduction> {
        Some(match self {
            Self::Sum => Reduction::Sum,
            Self::Mean => Reduction::Mean,
            Self::Min => Reduction::Min,
            Self::Max => Reduction::Max,
            Self::Var(ddof) => Reduction::Var { ddof },
            Self::Std(ddof) => Reduction::Std { ddof },
            Self::Sem(ddof) => Reduction::Sem { ddof },
            Self::Skew => Reduction::Skew,
            Self::Kurt => Reduction::Kurt,
            Self::Cov(ddof) => Reduction::Cov { ddof },
            Self::Corr => Reduction::Corr,
            _ => return None,
        })
    }

    pub(super) fn mathematical_minimum(self) -> usize {
        self.reduction().map_or(
            usize::from(!matches!(self, Self::Nunique)),
            Reduction::minimum_observations,
        )
    }
}
