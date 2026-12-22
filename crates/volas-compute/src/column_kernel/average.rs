//! Recursive averages with typed input gaps and explicitly initialized activity.

use volas_core::budget::MemoryBudget;
use volas_core::{Column, Result};
use crate::IndicatorOptions;

use crate::missing::{KernelClock, KernelRow};
use crate::raw::smoothing::SmoothingCodec;
use crate::raw::smoothing::Stage;

use crate::buf::{contiguous_input, dense_batch_output};
use super::{output, run};
use crate::missing::{column_seed_ordinary, is_dense_float, is_dense_within_band};

#[derive(Clone, Copy)]
pub(crate) enum Average {
    Ema,
    Initialized(f64),
}

pub(crate) fn smooth<const N: usize>(
    data: &Column, length: usize, average: Average, options: IndicatorOptions, budget: &MemoryBudget,
) -> Result<Column> {
    crate::params::validate_period(length)?;
    crate::params::validate_period(N)?;
    let len = data.len();
    let lookback = match average {
        Average::Initialized(_) => 0,
        _ => N.saturating_mul(length - 1),
    };
    let fast_path = match average {
        Average::Initialized(_) => is_dense_float(data),
        _ => is_dense_within_band(data) && column_seed_ordinary(data, lookback.saturating_add(1)),
    };
    if fast_path {
        return dense_batch_output(len, lookback, budget, |res| {
            let values = contiguous_input(data, res)?;
            let raw = match average {
                Average::Initialized(init) => crate::raw::kernels::ewma_with_init_in(&values, length, init, res, 0)?,
                _ => crate::raw::kernels::ema_cascade_in::<N>(&values, length, res, 0)?,
            };
            values.drop_in(res);
            Ok(raw)
        });
    }
    let initial = match average {
        Average::Ema => Stage::periodic(SmoothingCodec::ema(length)),
        Average::Initialized(init) => Stage::initialized(length, init),
    };
    run(&[data], 0, KernelClock::Recursive, options, budget, |rows, res| {
        let mut stages = [initial; N];
        output(res, len, (0..len).map(|row| {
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
