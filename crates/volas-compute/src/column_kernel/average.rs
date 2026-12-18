//! Recursive averages with typed input gaps and explicitly initialized activity.

use volas_core::{Column, MemoryBudget, Result};
use crate::IndicatorOptions;

use crate::missing::{KernelClock, KernelRow};
use crate::raw::smoothing::SmoothingCodec;
use crate::raw::smoothing::Stage;

use crate::buf::{admit_f64_vec, contiguous_input, dense_batch_output};
use super::{output, run};
use crate::missing::{is_dense_float, is_dense_within_band};

#[derive(Clone, Copy)]
pub(crate) enum Average {
    Ema,
    Initialized(f64),
}

pub(crate) fn smooth<const N: usize>(
    data: &Column, length: usize, average: Average, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    crate::params::validate_period(length)?;
    crate::params::validate_period(N)?;
    let len = data.len();
    let fast_path = match average {
        Average::Initialized(_) => is_dense_float(data),
        _ => is_dense_within_band(data),
    };
    if fast_path {
        let lookback = match average {
            Average::Initialized(_) => 0,
            _ => N.saturating_mul(length - 1),
        };
        return dense_batch_output(len, lookback, budget, |workspace| {
            let values = contiguous_input(data, workspace)?;
            let raw = match average {
                Average::Initialized(init) => crate::raw::kernels::ewma_with_init_in(&values, length, init, workspace, 0)?,
                _ => crate::raw::kernels::ema_cascade_in::<N>(&values, length, workspace, 0)?,
            };
            drop(values);
            admit_f64_vec(raw, workspace)
        });
    }
    let initial = match average {
        Average::Ema => Stage::periodic(SmoothingCodec::ema(length)),
        Average::Initialized(init) => Stage::initialized(length, init),
    };
    run(&[data], 0, KernelClock::Recursive, options, budget, |rows, workspace, _| {
        let mut stages = [initial; N];
        output(workspace, len, (0..len).map(|row| {
            if rows.row(row) == KernelRow::Gap {
                return None;
            }
            let mut value = data.get_f64(row);
            for stage in &mut stages {
                value = stage.advance(row, value, options.recursive_clock)?;
            }
            Some(value)
        }))
    })
}
