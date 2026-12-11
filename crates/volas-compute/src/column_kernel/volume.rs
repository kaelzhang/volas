use volas_core::materialization::AdmittedWorkspace;
use volas_core::{IndicatorOptions, NanPolicy, Result};
use volas_numeric::scale::{ScaledState, Total};
use volas_numeric::{wide::Wide, SpillBudget};

use crate::column_kernel::row_input::{IndicatorCursor, RowInput};
use crate::raw::indicators::group_a::{index_advance, pvt_add};
use crate::raw::indicators::group_b::wad_add;
use crate::raw::indicators::volume::{
    adosc_weights, money_flow_checked, money_flow_volume_in, obv_move, Adosc, CumulativeVolume,
};
use crate::raw::kernels::clock;
use crate::raw::smoothing;
use crate::state_words::{read_integer, write_integer, Words};

pub(crate) enum CumulativeActivity {
    Total {
        total: Total,
        previous: f64,
    },
    Oscillator {
        activity: Adosc,
        seen: usize,
    },
    VolumeIndex {
        index: Wide,
        close: f64,
        volume: f64,
    },
}

impl CumulativeActivity {
    pub(crate) const WORDS: usize = 2 + ScaledState::<3>::WORDS;

    pub(crate) fn new(kind: CumulativeVolume) -> Self {
        match kind {
            CumulativeVolume::AdOsc { .. } => Self::Oscillator {
                activity: Adosc(ScaledState::plain([0.0; 3])),
                seen: 0,
            },
            CumulativeVolume::Nvi | CumulativeVolume::Pvi => Self::VolumeIndex {
                index: Wide::of(1000.0),
                close: 0.0,
                volume: 0.0,
            },
            _ => Self::Total {
                total: Total::of(0.0),
                previous: 0.0,
            },
        }
    }

    pub(crate) fn read(
        kind: CumulativeVolume,
        words: Words<'_>,
        cursor: IndicatorCursor,
    ) -> Option<Self> {
        let Some(last) = cursor.last_observation else {
            return words.is_zero().then(|| Self::new(kind));
        };
        use CumulativeVolume::*;
        match kind {
            AdOsc { fast, slow } => {
                let seen = read_integer(&words.array::<2>(0))?;
                if seen > fast.max(slow).min(last - cursor.history_start + 1) {
                    return None;
                }
                let activity = Adosc(ScaledState::from_upper_state_in::<false>(&words.array::<{
                    ScaledState::<3>::WORDS
                }>(
                    2
                ))?);
                Some(Self::Oscillator { activity, seen })
            }
            Nvi | Pvi => {
                if !words.sub(5, Self::WORDS - 5).is_zero() {
                    return None;
                }
                Some(Self::VolumeIndex {
                    index: Wide::from_state_words(words.array(0))?,
                    close: words.get(3),
                    volume: words.get(4),
                })
            }
            _ => {
                if !words
                    .sub(Total::WORDS + 1, Self::WORDS - Total::WORDS - 1)
                    .is_zero()
                {
                    return None;
                }
                let total =
                    Total::from_upper_state_in::<false>(&words.array::<{ Total::WORDS }>(0))?;
                Some(Self::Total {
                    total,
                    previous: words.get(Total::WORDS),
                })
            }
        }
    }

    pub(crate) fn write(&self, words: &mut [f64], cursor: IndicatorCursor) {
        words.fill(0.0);
        if cursor.last_observation.is_none() {
            return;
        }
        match *self {
            Self::Total { total, previous } => {
                total.write_state_with(&[previous], &mut words[..Total::WORDS + 1])
            }
            Self::Oscillator { ref activity, seen } => {
                write_integer(seen, &mut words[..2]);
                activity.0.write_state(&mut words[2..]);
            }
            Self::VolumeIndex {
                index,
                close,
                volume,
            } => {
                words[..3].copy_from_slice(&index.state_words());
                words[3..5].copy_from_slice(&[close, volume]);
            }
        }
    }

    pub(crate) fn advance(
        &mut self,
        kind: CumulativeVolume,
        cursor: IndicatorCursor,
        row: usize,
        input: RowInput<'_>,
        options: IndicatorOptions,
        workspace: Option<&AdmittedWorkspace>,
    ) -> Result<(bool, Option<f64>)> {
        use CumulativeVolume::*;
        let policy = options.nan_policy;
        let first = cursor.last_observation.is_none();
        let result = match (self, kind) {
            (Self::Total { total, .. }, Ad) => {
                let Some(flow) = flow(input, policy, workspace)? else {
                    return Ok((false, None));
                };
                total.add(flow);
                total.value()
            }
            (Self::Oscillator { activity, seen }, AdOsc { fast, slow }) => {
                let Some(flow) = flow(input, policy, workspace)? else {
                    return Ok((false, None));
                };
                let mut candidate = Adosc(activity.0);
                let elapsed =
                    clock::elapsed(options.recursive_clock, row, cursor.last_observation, 1);
                if first {
                    candidate.0 = ScaledState::plain([flow; 3]);
                } else if elapsed > 1 {
                    candidate
                        .0
                        .advance(|[line, previous_fast, previous_slow], scale| {
                            let line = line + flow * scale;
                            let average = |previous, period| {
                                let alpha = smoothing::ema_k(period);
                                if alpha == 1.0 {
                                    return line;
                                }
                                smoothing::position_decay_wide(
                                    Wide::of(previous),
                                    Wide::of(line),
                                    alpha,
                                    elapsed,
                                    true,
                                )
                                .value()
                            };
                            [
                                line,
                                average(previous_fast, fast),
                                average(previous_slow, slow),
                            ]
                        });
                } else {
                    candidate.step_flow(flow, adosc_weights(fast, slow));
                }
                if crate::missing::admit_value(Some(candidate.0.words()[0]), policy)?
                    == crate::missing::KernelRow::Gap
                {
                    let scale = candidate.0.scale();
                    let [_, f, s] = activity
                        .0
                        .words()
                        .map(|v| scale.convert(v, activity.0.scale()));
                    activity.0 = ScaledState::scaled([f64::NAN, f, s], scale);
                    return Ok((true, None));
                }
                *activity = candidate;
                let result =
                    (*seen >= fast.max(slow) - 1).then(|| activity.value(*seen, fast, slow));
                *seen = seen.saturating_add(1).min(fast.max(slow));
                return Ok((true, result));
            }
            (Self::Total { total, previous }, Obv) => {
                if !input.complete(2, policy) {
                    return Ok((false, None));
                }
                let Some([price]) = input.read([0], policy)? else {
                    return Ok((false, None));
                };
                let term = if !first && *previous == price {
                    -0.0
                } else {
                    let Some([volume]) = input.read([1], policy)? else {
                        return Ok((false, None));
                    };
                    if price.is_nan() || volume.is_nan() {
                        f64::NAN
                    } else if first {
                        volume
                    } else {
                        obv_move(*previous, price, volume)
                    }
                };
                *total = if first {
                    Total::of(term)
                } else {
                    total.plus(term)
                };
                *previous = price;
                total.value()
            }
            (Self::Total { total, previous }, Pvt) => {
                if !input.complete(2, policy) {
                    return Ok((false, None));
                }
                let Some([price]) = input.read([0], policy)? else {
                    return Ok((false, None));
                };
                if !first {
                    let Some([volume]) = input.read([1], policy)? else {
                        return Ok((false, None));
                    };
                    pvt_add(total, price, *previous, volume);
                }
                *previous = price;
                total.value()
            }
            (Self::Total { total, previous }, Wad) => {
                let Some([high, low, close]) = input.read([0, 1, 2], policy)? else {
                    return Ok((false, None));
                };
                if close.is_nan() || (!first && previous.is_nan()) {
                    total.add(f64::NAN);
                } else if !first && close != *previous {
                    let extent = if close > *previous { low } else { high };
                    if extent.is_nan() {
                        total.add(f64::NAN);
                    } else {
                        wad_add(total, high, low, close, *previous);
                    }
                }
                *previous = close;
                total.value()
            }
            (
                Self::VolumeIndex {
                    index,
                    close,
                    volume,
                },
                Nvi | Pvi,
            ) => {
                let Some([price, size]) = input.read([0, 1], policy)? else {
                    return Ok((false, None));
                };
                if price.is_nan() || size.is_nan() {
                    *index = Wide::NAN;
                } else if !first
                    && ((matches!(kind, Nvi) && size < *volume)
                        || (matches!(kind, Pvi) && size > *volume))
                {
                    *index = index_advance(*index, price, *close);
                }
                *close = price;
                *volume = size;
                index.value()
            }
            _ => unreachable!("cumulative state matches its kernel"),
        };
        Ok((true, Some(result)))
    }
}

fn flow(
    input: RowInput<'_>,
    policy: NanPolicy,
    workspace: Option<&AdmittedWorkspace>,
) -> Result<Option<f64>> {
    if !input.complete(4, policy) {
        return Ok(None);
    }
    let Some([high, low]) = input.read([0, 1], policy)? else {
        return Ok(None);
    };
    if high <= low {
        return Ok(Some(0.0));
    }
    let Some(values @ [high, low, close, volume]) = input.read([0, 1, 2, 3], policy)? else {
        return Ok(None);
    };
    if values.iter().any(|value| value.is_nan()) {
        return Ok(Some(f64::NAN));
    }
    let ieee = || ((close - low) - (high - close)) / (high - low) * volume;
    if values.iter().any(|value| value.is_infinite()) {
        return Ok(Some(ieee()));
    }
    let Some(workspace) = workspace else {
        // Finite recovery is charged in the evaluation pass. Its preflight
        // counterpart only needs to classify the operands of this bar.
        let (value, recovery) = money_flow_checked(high, low, close, volume);
        return Ok(Some(if recovery { 0.0 } else { value }));
    };
    let spill = SpillBudget::new(u128::from(workspace.remaining_bytes().unwrap_or(0)));
    money_flow_volume_in(values, || Ok(&spill)).map(Some)
}
