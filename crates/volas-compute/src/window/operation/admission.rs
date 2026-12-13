//! Window admission from operand metadata and the selected execution geometry.

use super::{
    bytes, converted_pair_types, forward_padding, input_bytes, numeric_output,
    BufferKind, Column, DType, EwmMetric, KernelLayout, ObservationPlan, Result, SizeLayout,
    SlidingReduction, ValiditySpec, VolasError, WindowError, WindowMetric, WindowRequest,
};

impl WindowRequest {
    fn output_floor(self, source: &Column, dense: bool) -> BufferKind {
        if dense && self.can_borrow_statistic(source) {
            return BufferKind::f64_with_missing_prefix(source.len());
        }
        match self {
            Self::Trailing {
                metric: WindowMetric::First | WindowMetric::Last,
                ..
            } => {
                let rows = source.len();
                let dtype = source.dtype();
                let validity = volas_core::ValiditySpec::None;
                if dtype == DType::Utf8 {
                    BufferKind::StrColumn {
                        rows,
                        spare_rows: 0,
                        payload_bytes: 0,
                        spare_bytes: 0,
                        validity,
                    }
                } else {
                    BufferKind::FixedColumn {
                        dtype,
                        rows,
                        spare: 0,
                        validity,
                    }
                }
            }
            Self::Trailing {
                metric: WindowMetric::Count | WindowMetric::Nunique,
                ..
            } => numeric_output(source.len(), DType::I64),
            Self::Trailing {
                metric:
                    WindowMetric::Median
                    | WindowMetric::Sum
                    | WindowMetric::Mean
                    | WindowMetric::Min
                    | WindowMetric::Max,
                min_periods,
                options,
                center: false,
                ..
            } if min_periods.max(options.min_count) <= 1 && dense => BufferKind::FixedColumn {
                dtype: DType::F64,
                rows: source.len(),
                spare: 0,
                validity: ValiditySpec::None,
            },
            _ => numeric_output(source.len(), DType::F64),
        }
    }

    fn dense_kernel(
        source: &Column,
        metric: WindowMetric,
        rows: usize,
        window: usize,
        forward: usize,
        inspect: bool,
    ) -> KernelLayout {
        let kernel = KernelLayout::new(metric, rows, window);
        if forward != 0 {
            return kernel;
        }
        match metric {
            WindowMetric::Skew | WindowMetric::Kurt if inspect => kernel.dense_moments(source),
            // Dense moment normalization may need scratch, depending on value magnitudes.
            WindowMetric::Skew | WindowMetric::Kurt => KernelLayout::default(),
            WindowMetric::Cov(_) | WindowMetric::Corr => kernel.dense_pair(rows, window),
            _ => kernel,
        }
    }

    pub(super) fn size_layout(
        self,
        source: &Column,
        other: Option<&Column>,
        inspect: bool,
    ) -> Result<SizeLayout> {
        let n = source.len();
        self.validate_operand_shapes(source, other)?;
        let dense = |column: &Column| dense_for_sizing(column, inspect);
        let native = matches!(
            self,
            Self::Trailing {
                metric: WindowMetric::Count
                    | WindowMetric::Nunique
                    | WindowMetric::First
                    | WindowMetric::Last,
                ..
            }
        );
        let f32_sum = matches!(self, Self::Trailing { metric: WindowMetric::Sum, .. })
            && source.dtype() == DType::F32;
        let source_dense = !native && !f32_sum && dense(source);
        let output = self.output_floor(source, source_dense);
        if let Self::Trailing {
            window,
            center,
            metric,
            ..
        } = self
        {
            let paired = metric.paired();
            let complete = source_dense && (!paired || other.is_some_and(dense));
            if let Some(reduction) = metric
                .reduction()
                .filter(|_| complete || !converted_pair_types(metric, source, other))
            {
                let forward = forward_padding(n, window, center);
                let input_len = n
                    .checked_add(forward)
                    .ok_or_else(|| VolasError::from(WindowError::Padding))?;
                if !complete {
                    let workspace =
                        SlidingReduction::workspace_bytes_for(reduction, source, window.min(n));
                    return Ok(SizeLayout {
                        output,
                        workspace,
                        kernel: KernelLayout::default(),
                        classification_floor: None,
                    });
                }
                let dense_output = if forward != 0 {
                    BufferKind::FixedColumn {
                        dtype: DType::F64,
                        rows: n,
                        spare: forward,
                        validity: ValiditySpec::Bitmap { rows: n },
                    }
                } else if paired {
                    // Dense pair windows publish an inline warm-up with their Vec-backed result.
                    BufferKind::FixedColumn {
                        dtype: DType::F64,
                        rows: n,
                        spare: 0,
                        validity: ValiditySpec::None,
                    }
                } else {
                    output
                };
                let kernel =
                    Self::dense_kernel(source, metric, input_len, window, forward, inspect);
                let staged = kernel.bytes()
                    + input_bytes(source, input_len, forward)
                    + other
                        .filter(|right| metric.paired() && !std::ptr::eq(source, *right))
                        .map_or(0, |right| input_bytes(right, input_len, forward));
                // Unknown floats may take the typed reduction after classification.
                let classification_floor =
                    if !inspect && !paired && source.known_input_fact().is_none() {
                        let typed =
                            SlidingReduction::workspace_bytes_for(reduction, source, window.min(n));
                        Some((output, typed.min(staged)))
                    } else {
                        None
                    };
                return Ok(SizeLayout {
                    output: dense_output,
                    workspace: staged,
                    kernel,
                    classification_floor,
                });
            }
        }
        let (forward, paired, numeric) = match self {
            Self::Trailing {
                metric: WindowMetric::First | WindowMetric::Last,
                ..
            } => (0, false, false),
            Self::Trailing {
                metric: WindowMetric::Count,
                ..
            } => {
                source.require_numeric()?;
                (0, false, false)
            }
            Self::Trailing {
                metric: WindowMetric::Nunique,
                ..
            } => (0, false, false),
            Self::Trailing {
                window,
                center,
                metric,
                ..
            } => (forward_padding(n, window, center), metric.paired(), true),
            Self::Ewm { metric, .. } => (
                0,
                matches!(metric, EwmMetric::Cov { .. } | EwmMetric::Corr),
                true,
            ),
        };
        let input_len = n
            .checked_add(forward)
            .ok_or_else(|| VolasError::from(WindowError::Padding))?;
        let mut staged = 0;
        if numeric {
            let complete = source_dense && (!paired || other.is_some_and(dense));
            if !complete {
                staged += ObservationPlan::scratch_bytes(n);
            }
            staged += input_bytes(source, input_len, forward);
            if let Some(right) = other.filter(|right| paired && !std::ptr::eq(source, *right)) {
                staged += input_bytes(right, input_len, forward);
            }
            if forward > 0 {
                staged += bytes::<f64>(input_len);
            }
        }
        let kernel = if let Self::Trailing { metric, window, .. } = self {
            KernelLayout::new(metric, input_len, window)
        } else {
            KernelLayout::default()
        };
        Ok(SizeLayout {
            output,
            workspace: staged + kernel.bytes(),
            kernel,
            classification_floor: None,
        })
    }

    pub(super) fn validate_operand_shapes(
        self,
        source: &Column,
        other: Option<&Column>,
    ) -> Result<()> {
        if other.is_some_and(|right| right.len() != source.len()) {
            return Err(WindowError::Shape.into());
        }
        let paired = match self {
            Self::Trailing {
                metric: WindowMetric::First | WindowMetric::Last,
                ..
            } => return Ok(()),
            Self::Trailing { metric, .. } => metric.paired(),
            Self::Ewm { metric, .. } => metric.paired(),
        };
        source.require_numeric()?;
        if paired {
            other
                .ok_or_else(|| VolasError::Value("a pairwise window requires two inputs".into()))?
                .require_numeric()?;
        }
        Ok(())
    }
}

fn dense_for_sizing(column: &Column, inspect: bool) -> bool {
    if inspect {
        return crate::missing::is_dense_float(column);
    }
    column.dtype().is_float()
        && !column.validity().has_nulls()
        && column
            .known_input_fact()
            .is_none_or(|fact| fact <= volas_core::missing::InputFact::Finite)
}
