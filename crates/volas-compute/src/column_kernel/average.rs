//! Recursive averages with typed input gaps and explicitly initialized activity.

use volas_core::{Column, IndicatorOptions, MemoryBudget, Result};

use crate::missing::{KernelClock, KernelRow};
use crate::raw::smoothing::SmoothingCodec;
use crate::raw::smoothing::Stage;

use super::{
    contiguous_input, contiguous_input_bytes, dense_output, output, period, run,
};
use crate::missing::{is_dense_float, is_dense_within_band};

#[derive(Clone, Copy)]
pub(crate) enum Average {
    Ema,
    Initialized(f64),
}

pub(crate) fn smooth<const N: usize>(
    data: &Column, length: usize, average: Average, options: IndicatorOptions, budget: &mut MemoryBudget,
) -> Result<Column> {
    period(length)?;
    period(N)?;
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
        let scratch = len as u128 * size_of::<f64>() as u128 + contiguous_input_bytes(data);
        return dense_output(len, lookback, scratch, budget, |workspace| {
            let values = contiguous_input(data, workspace, 0)?;
            Ok(match average {
                Average::Initialized(init) => crate::raw::kernels::ewma_with_init(&values, length, init),
                _ => crate::raw::kernels::ema_cascade::<N>(&values, length),
            })
        });
    }
    let initial = match average {
        Average::Ema => Stage::periodic(SmoothingCodec::ema(length)),
        Average::Initialized(init) => Stage::initialized(length, init),
    };
    run(&[data], 0, KernelClock::Recursive, options, 1, budget, |rows, _, admitted, slot| {
        let mut stages = [initial; N];
        output(admitted, slot, len, (0..len).map(|row| {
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
