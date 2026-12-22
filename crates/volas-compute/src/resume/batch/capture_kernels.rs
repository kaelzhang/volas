//! Tier 2 fused single-pass dense capture kernels for GainLoss (RSI/CMO),
//! Volatility (ATR/NATR), Directional (DM/DI/DX/ADX/ADXR), and Parabolic SAR.

#![allow(clippy::neg_cmp_op_on_partial_ord)]

use super::super::activity::Deferred;
use super::super::direction::Direction;
use super::super::directional::DirectionalStage;
use super::super::gain_loss::{GainLossActivity, GainLossCodec};
use super::super::volatility::VolatilityActivity;
use super::super::{Activity, Body, IndicatorCodec, IndicatorCursor, IndicatorState, Words};
use super::capture::{finish_dense_capture, next_segment_end, CAPTURE_ROLE, MARKS_ROLE};
use super::{CaptureRequest, IndicatorCapture};
use crate::buf::{alloc_filled, HeldVec};
use crate::missing::{is_dense_float, is_dense_within_band};
use crate::raw::indicators::directional::{di_read, dm_values, dx_read, DirectionalLine};
use crate::raw::indicators::trend::volatility::codec::Projection as VolatilityProjection;
use crate::raw::indicators::trend::volatility::Atr;
use crate::raw::indicators::{cmo_change, natr_value, tr_value, Parabolic, VolatilityCodec, RSI_STATE};
use crate::raw::smoothing::{ema_blend_plain, Wilder};
use crate::state_words::{write_integer, write_optional_row};
use crate::Clock;
use volas_core::budget::MemoryReservation;
use volas_core::{Result, VolasError};
use volas_numeric::algebra::ratio_product;
use volas_numeric::scale::{lower, ScalePower, ScaledState};
use volas_numeric::state_words::decode_unsigned;
use volas_numeric::wide::Wide;

#[inline(always)]
fn within_span_or_zero(value: f64) -> bool {
    value.is_finite() && (value == 0.0 || ScalePower::within_span(value))
}

#[inline(always)]
fn sums_within_span(plus: f64, minus: f64, tr: f64) -> bool {
    within_span_or_zero(plus) && within_span_or_zero(minus) && within_span_or_zero(tr)
}

#[inline(always)]
fn gain_loss_output(gain: f64, loss: f64, cmo: bool) -> f64 {
    let total = gain + loss;
    if total == 0.0 {
        0.0
    } else if cmo {
        100.0 * ((gain - loss) / total)
    } else {
        ratio_product(gain, total, 100.0)
    }
}

#[inline(always)]
fn adxr_full_bitmap(count: usize) -> f64 {
    let unset = 32 - count.min(32);
    f64::from(u32::MAX.checked_shr(unset as u32).unwrap_or(0))
}

#[inline(always)]
fn sar_limit_proven(stop: f64, previous: f64, current: f64, long: bool) -> f64 {
    if long {
        let limit = if current < previous { current } else { previous };
        if stop > limit { limit } else { stop }
    } else {
        let limit = if current > previous { current } else { previous };
        if stop < limit { limit } else { stop }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn step_directional_sums(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    row: usize,
    pf: f64,
    plus: &mut f64,
    minus: &mut f64,
    tr: &mut f64,
) -> f64 {
    let (h, l) = (high[row], low[row]);
    let [dp, dm] = dm_values::<true>([h, high[row - 1], l, low[row - 1]]);
    let tr_term = tr_value([h, l, close[row - 1]]);
    *plus = *plus - *plus / pf + dp;
    *minus = *minus - *minus / pf + dm;
    *tr = *tr - *tr / pf + tr_term;
    h
}

impl IndicatorCodec {
    pub(super) fn capture_dense_gain_loss(
        &self,
        codec: GainLossCodec,
        request: &CaptureRequest<'_>,
        origin: usize,
        len: usize,
        res: &mut MemoryReservation,
    ) -> Result<Option<IndicatorCapture>> {
        let column = request.input.columns[0];
        let Some(data) = column.as_f64() else { return Ok(None); };
        if !is_dense_within_band(column) || !column.input_fact().is_bounded() {
            return Ok(None);
        }
        let (period, cmo) = codec.parameters();
        let mut marks_out = HeldVec::try_alloc(request.marks.len(), res, MARKS_ROLE)?;
        let mut out = alloc_filled(res, len, 0.0, CAPTURE_ROLE)?;
        let marks = request.marks;

        let build_activity = |pos: usize, words: &[f64; GainLossActivity::WORDS]| {
            let cursor = IndicatorCursor {
                history_start: origin,
                next_row: origin + pos,
                last_observation: Some(origin + pos - 1),
            };
            let at = |i| words[i];
            let reader = Words { at: &at, start: 0, len: words.len() };
            let activity = Activity::read(&self.kernel, reader, cursor)?;
            Some(self.assemble(cursor, Body::Activity(Box::new(activity))))
        };

        let build_seed_state = |pos: usize| {
            let mut words = [0.0_f64; GainLossActivity::WORDS];
            write_integer(pos.min(period.saturating_add(1)), &mut words[0..2]);
            words[3] = data[pos - 1];
            let mut sums = [0.0_f64; 2];
            let mut wide = [Wide::of(0.0); 2];
            let mut lowered = [Wide::of(0.0); 2];
            if period > 1 && pos >= 2 {
                for &[prior, value] in data[..pos].array_windows() {
                    let change = value - prior;
                    let side = usize::from(change < 0.0);
                    let amount = if side == 0 { change } else { -change };
                    sums[side] += amount;
                    wide[side] = wide[side] + Wide::of(amount);
                    let lc = lower(value) - lower(prior);
                    let lside = usize::from(lc < 0.0);
                    lowered[lside] = lowered[lside] + Wide::of(lc.abs());
                }
            }
            words[4..6].copy_from_slice(&sums);
            for (sum, dst) in wide.into_iter().chain(lowered).zip(words[6..18].chunks_exact_mut(3)) {
                dst.copy_from_slice(&sum.state_words());
            }
            words[18] = 1.0;
            words[19] = 1.0;
            build_activity(pos, &words)
        };

        let build_steady_state = |pos: usize, gain: f64, loss: f64| {
            let mut words = [0.0_f64; GainLossActivity::WORDS];
            write_integer(period.saturating_add(1), &mut words[0..2]);
            words[2] = 1.0;
            words[3] = data[pos - 1];
            ScaledState::plain([gain, loss]).write_state(&mut words[4..4 + RSI_STATE]);
            build_activity(pos, &words)
        };

        let run = (|| -> Result<Option<IndicatorState>> {
            let mut mark_idx = 0usize;
            if mark_idx < marks.len() && marks[mark_idx].0 == origin + 1 {
                let Some(st) = build_seed_state(1) else { return Ok(None); };
                marks_out.try_push((origin + 1, st), res, MARKS_ROLE)?;
                mark_idx += 1;
            }
            if period == 1 {
                let mut pos = 1usize;
                while pos < len {
                    let seg_end = next_segment_end(marks, mark_idx, origin, len);
                    if cmo {
                        for i in pos..seg_end { out[i] = cmo_change(&[data[i - 1], data[i]]); }
                    } else {
                        for i in pos..seg_end { out[i] = if data[i] > data[i - 1] { 100.0 } else { 0.0 }; }
                    }
                    pos = seg_end;
                    if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                        let Some(st) = build_seed_state(pos) else { return Ok(None); };
                        marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                        mark_idx += 1;
                    }
                }
                return Ok(build_seed_state(len));
            }

            let mut sums = [0.0_f64; 2];
            for local_row in 1..period.min(len) {
                let change = data[local_row] - data[local_row - 1];
                let side = usize::from(change < 0.0);
                sums[side] += if side == 0 { change } else { -change };
                let pos = local_row + 1;
                if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                    let Some(st) = build_seed_state(pos) else { return Ok(None); };
                    marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                    mark_idx += 1;
                }
            }
            if len <= period { return Ok(build_seed_state(len)); }

            let change = data[period] - data[period - 1];
            let side = usize::from(change < 0.0);
            sums[side] += if side == 0 { change } else { -change };
            if !sums[0].is_finite() || !sums[1].is_finite() { return Ok(None); }
            let mut gain = sums[0] / period as f64;
            let mut loss = sums[1] / period as f64;
            if (sums[0] > 0.0 && !ScalePower::within_span(gain))
                || (sums[1] > 0.0 && !ScalePower::within_span(loss))
                || !gain.is_finite() || !loss.is_finite()
            {
                return Ok(None);
            }
            out[period] = gain_loss_output(gain, loss, cmo);
            if mark_idx < marks.len() && marks[mark_idx].0 == origin + period + 1 {
                let Some(st) = build_steady_state(period + 1, gain, loss) else { return Ok(None); };
                marks_out.try_push((origin + period + 1, st), res, MARKS_ROLE)?;
                mark_idx += 1;
            }

            let avg = Wilder::new(period);
            let mut pos = period + 1;
            let mut prior = data[period];
            while pos < len {
                let seg_end = next_segment_end(marks, mark_idx, origin, len);
                while pos < seg_end {
                    let chunk_end = seg_end.min(pos.saturating_add(ScalePower::SPAN));
                    if cmo {
                        for (slot, &cur) in out[pos..chunk_end].iter_mut().zip(&data[pos..chunk_end]) {
                            let d = cur - prior;
                            prior = cur;
                            (gain, loss) = avg.gain_loss::<true>(gain, loss, d);
                            let total = gain + loss;
                            *slot = if total == 0.0 { 0.0 } else { 100.0 * ((gain - loss) / total) };
                        }
                    } else {
                        for (slot, &cur) in out[pos..chunk_end].iter_mut().zip(&data[pos..chunk_end]) {
                            let d = cur - prior;
                            prior = cur;
                            (gain, loss) = avg.gain_loss::<true>(gain, loss, d);
                            let total = gain + loss;
                            *slot = if total == 0.0 { 0.0 } else { ratio_product(gain, total, 100.0) };
                        }
                    }
                    pos = chunk_end;
                    if !within_span_or_zero(gain) || !within_span_or_zero(loss) { return Ok(None); }
                }
                if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                    let Some(st) = build_steady_state(pos, gain, loss) else { return Ok(None); };
                    marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                    mark_idx += 1;
                }
            }
            Ok(build_steady_state(len, gain, loss))
        })();

        finish_dense_capture(run, out, marks_out, len, period, res)
    }

    pub(super) fn capture_dense_volatility(
        &self,
        codec: VolatilityCodec,
        request: &CaptureRequest<'_>,
        origin: usize,
        len: usize,
        res: &mut MemoryReservation,
    ) -> Result<Option<IndicatorCapture>> {
        let is_natr = match codec.projection() {
            VolatilityProjection::Atr => false,
            VolatilityProjection::Natr => true,
            _ => return Ok(None),
        };
        let cols = request.input.columns;
        if cols.len() != 3
            || !cols.iter().all(|c| is_dense_within_band(c) && c.input_fact().is_bounded())
        {
            return Ok(None);
        }
        let (Some(high), Some(low), Some(close)) =
            (cols[0].as_f64(), cols[1].as_f64(), cols[2].as_f64())
        else { return Ok(None); };
        let period = codec.atr_period();
        let seed_rows = codec.seed_rows();

        let mut marks_out = HeldVec::try_alloc(request.marks.len(), res, MARKS_ROLE)?;
        let mut out = alloc_filled(res, len, 0.0, CAPTURE_ROLE)?;
        let marks = request.marks;

        let build_warmup_state = |pos: usize, res: &mut MemoryReservation| -> Result<Option<IndicatorState>> {
            let mut header = [0.0_f64; 3];
            write_integer(pos, &mut header[1..3]);
            let at = |i: usize| -> f64 {
                if i < 3 { header[i] } else {
                    let (r, slot) = ((i - 3) / 3, (i - 3) % 3);
                    match slot { 0 => high[r], 1 => low[r], _ => close[r] }
                }
            };
            let cursor = IndicatorCursor {
                history_start: origin, next_row: origin + pos, last_observation: Some(origin + pos - 1),
            };
            let reader = Words { at: &at, start: 0, len: 3 + 3 * pos };
            match VolatilityActivity::decode(codec, reader, cursor, res) {
                Ok(act) => Ok(Some(self.assemble(cursor, Body::Volatility(Box::new(act))))),
                Err(err @ VolasError::Memory(_)) => Err(err),
                Err(_) => Ok(None),
            }
        };

        let build_bound_state = |pos: usize, atr: f64, res: &mut MemoryReservation| -> Result<Option<IndicatorState>> {
            let mut words = [0.0_f64; 3 + VolatilityCodec::MAX_BOUND_WORDS];
            words[0] = 1.0;
            write_integer(seed_rows, &mut words[1..3]);
            words[3..6].copy_from_slice(&Atr::plain(atr).words());
            words[6] = close[pos - 1];
            words[7..11].copy_from_slice(&[if is_natr { 2.0 } else { 1.0 }, period as f64, 0.0, 0.0]);
            let cursor = IndicatorCursor {
                history_start: origin, next_row: origin + pos, last_observation: Some(origin + pos - 1),
            };
            let at = |i| words[i];
            let reader = Words { at: &at, start: 0, len: 3 + codec.bound_words() };
            match VolatilityActivity::decode(codec, reader, cursor, res) {
                Ok(act) => Ok(Some(self.assemble(cursor, Body::Volatility(Box::new(act))))),
                Err(err @ VolasError::Memory(_)) => Err(err),
                Err(_) => Ok(None),
            }
        };

        let run = (|| -> Result<Option<IndicatorState>> {
            let mut mark_idx = 0usize;
            if mark_idx < marks.len() && marks[mark_idx].0 == origin + 1 {
                let Some(st) = build_warmup_state(1, res)? else { return Ok(None); };
                marks_out.try_push((origin + 1, st), res, MARKS_ROLE)?;
                mark_idx += 1;
            }
            if period == 1 {
                if len == 1 { return build_warmup_state(1, res); }
                let (mut pos, mut atr) = (1usize, 0.0);
                while pos < len {
                    let seg_end = next_segment_end(marks, mark_idx, origin, len);
                    for i in pos..seg_end {
                        let tr = tr_value([high[i], low[i], close[i - 1]]);
                        if !within_span_or_zero(tr) { return Ok(None); }
                        atr = tr;
                        out[i] = if is_natr { natr_value(tr, close[i]) } else { tr };
                    }
                    pos = seg_end;
                    if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                        let Some(st) = build_bound_state(pos, atr, res)? else { return Ok(None); };
                        marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                        mark_idx += 1;
                    }
                }
                return build_bound_state(len, atr, res);
            }

            let mut sum = 0.0;
            for local_row in 1..period.min(len) {
                sum += tr_value([high[local_row], low[local_row], close[local_row - 1]]);
                let pos = local_row + 1;
                if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                    let Some(st) = build_warmup_state(pos, res)? else { return Ok(None); };
                    marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                    mark_idx += 1;
                }
            }
            if len <= period { return build_warmup_state(len, res); }

            sum += tr_value([high[period], low[period], close[period - 1]]);
            if !within_span_or_zero(sum) { return Ok(None); }
            let mut atr = sum / period as f64;
            if !atr.is_finite() || (sum > 0.0 && !ScalePower::within_span(atr)) { return Ok(None); }
            out[period] = if is_natr { natr_value(atr, close[period]) } else { atr };
            if mark_idx < marks.len() && marks[mark_idx].0 == origin + period + 1 {
                let Some(st) = build_bound_state(period + 1, atr, res)? else { return Ok(None); };
                marks_out.try_push((origin + period + 1, st), res, MARKS_ROLE)?;
                mark_idx += 1;
            }

            let avg = Wilder::new(period);
            let mut pos = period + 1;
            while pos < len {
                let seg_end = next_segment_end(marks, mark_idx, origin, len);
                while pos < seg_end {
                    let chunk_end = seg_end.min(pos.saturating_add(ScalePower::SPAN));
                    if is_natr {
                        for i in pos..chunk_end {
                            atr = avg.plain(atr, tr_value([high[i], low[i], close[i - 1]]));
                            out[i] = natr_value(atr, close[i]);
                        }
                    } else {
                        for i in pos..chunk_end {
                            atr = avg.plain(atr, tr_value([high[i], low[i], close[i - 1]]));
                            out[i] = atr;
                        }
                    }
                    pos = chunk_end;
                    if !within_span_or_zero(atr) { return Ok(None); }
                }
                if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                    let Some(st) = build_bound_state(pos, atr, res)? else { return Ok(None); };
                    marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                    mark_idx += 1;
                }
            }
            build_bound_state(len, atr, res)
        })();

        finish_dense_capture(run, out, marks_out, len, seed_rows.saturating_sub(1), res)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn capture_dense_directional(
        &self,
        line: DirectionalLine,
        period: usize,
        request: &CaptureRequest<'_>,
        origin: usize,
        len: usize,
        res: &mut MemoryReservation,
    ) -> Result<Option<IndicatorCapture>> {
        if period <= 1 { return Ok(None); }
        let is_adxr = matches!(line, DirectionalLine::Adxr);
        if is_adxr && decode_unsigned((origin + len - 1) as f64) != Some(origin + len - 1) {
            return Ok(None);
        }
        let cols = request.input.columns;
        if !cols.iter().all(|c| is_dense_within_band(c) && c.input_fact().is_bounded()) {
            return Ok(None);
        }
        let (Some(high), Some(low)) = (cols[0].as_f64(), cols[1].as_f64()) else { return Ok(None); };
        let movement = line.movement();
        let close = if movement { &[][..] } else {
            let Some(c) = cols[2].as_f64() else { return Ok(None); };
            c
        };

        let lookback = match line {
            DirectionalLine::PlusMovement | DirectionalLine::MinusMovement => period - 1,
            DirectionalLine::PlusIndicator | DirectionalLine::MinusIndicator | DirectionalLine::Dx => period,
            DirectionalLine::Adx => period.saturating_mul(2).saturating_sub(1),
            DirectionalLine::Adxr => period.saturating_mul(3).saturating_sub(2),
        };
        let pos_clock = self.options.recursive_clock == Clock::Positions;
        let mut marks_out = HeldVec::try_alloc(request.marks.len(), res, MARKS_ROLE)?;
        let mut out = alloc_filled(res, len, 0.0, CAPTURE_ROLE)?;
        let marks = request.marks;

        #[allow(clippy::too_many_arguments)]
        let build_state = |pos: usize, sums: [f64; 3], dx: f64, adx: f64, adx_seen: usize,
                           previous_dx: Option<usize>, adx_buf: &[f64],
                           res: &mut MemoryReservation| -> Result<Option<IndicatorState>> {
            let previous = (pos > 1).then_some(origin + pos - 1);
            let mut core = [0.0_f64; DirectionalStage::WORDS];
            write_integer(pos - 1, &mut core[0..2]);
            write_optional_row(previous, &mut core[2..5]);
            core[5] = dx;
            core[6] = adx;
            write_integer(adx_seen, &mut core[7..9]);
            write_optional_row(previous_dx, &mut core[9..12]);
            write_optional_row(Some(origin + pos - 1), &mut core[12..15]);
            core[15] = high[pos - 1];
            core[16] = low[pos - 1];
            if !movement { Deferred::Number(close[pos - 1]).write(&mut core[17..19]); }
            ScaledState::plain(sums).write_state(&mut core[20..25]);

            let cursor = IndicatorCursor {
                history_start: origin, next_row: origin + pos, last_observation: previous,
            };
            let decoded = if is_adxr {
                let count = adx_seen.saturating_sub(period - 1).min(period);
                let mut count_words = [0.0_f64; 2];
                write_integer(count, &mut count_words);
                let lag_start = pos - count;
                let total_len = DirectionalStage::WORDS + 2 + 2 * count + count.div_ceil(32);
                let at = |i: usize| -> f64 {
                    if i < DirectionalStage::WORDS { return core[i]; }
                    let j = i - DirectionalStage::WORDS;
                    if j < 2 { count_words[j] }
                    else if j < 2 + count { (origin + lag_start + (j - 2)) as f64 }
                    else if j < 2 + 2 * count { adx_buf[lag_start + (j - 2 - count)] }
                    else { adxr_full_bitmap(count.saturating_sub((j - 2 - 2 * count) * 32)) }
                };
                Direction::decode(line, period, Words { at: &at, start: 0, len: total_len }, cursor, res)
            } else {
                let at = |i| core[i];
                Direction::decode(line, period, Words { at: &at, start: 0, len: DirectionalStage::WORDS }, cursor, res)
            };
            match decoded {
                Ok(dir) => Ok(Some(self.assemble(cursor, Body::Direction(Box::new(dir))))),
                Err(err @ VolasError::Memory(_)) => Err(err),
                Err(_) => Ok(None),
            }
        };

        let pf = period as f64;
        let run = (|| -> Result<Option<IndicatorState>> {
            let mut mark_idx = 0usize;
            if mark_idx < marks.len() && marks[mark_idx].0 == origin + 1 {
                let Some(st) = build_state(1, [0.0; 3], 0.0, 0.0, 0, None, &out, res)? else { return Ok(None); };
                marks_out.try_push((origin + 1, st), res, MARKS_ROLE)?;
                mark_idx += 1;
            }
            if len == 1 { return build_state(1, [0.0; 3], 0.0, 0.0, 0, None, &out, res); }

            if movement {
                let plus_mv = matches!(line, DirectionalLine::PlusMovement);
                let make_sums = |s: f64| if plus_mv { [s, 0.0, 0.0] } else { [0.0, s, 0.0] };
                let mut s = 0.0;
                for row in 1..period.min(len) {
                    let [dp, dm] = dm_values::<true>([high[row], high[row - 1], low[row], low[row - 1]]);
                    s += if plus_mv { dp } else { dm };
                    if row == period - 1 { out[row] = s; }
                    let pos = row + 1;
                    if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                        if !within_span_or_zero(s) { return Ok(None); }
                        let Some(st) = build_state(pos, make_sums(s), 0.0, 0.0, 0, None, &out, res)? else { return Ok(None); };
                        marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                        mark_idx += 1;
                    }
                }
                if !within_span_or_zero(s) { return Ok(None); }
                if len <= period { return build_state(len, make_sums(s), 0.0, 0.0, 0, None, &out, res); }
                let mut pos = period;
                while pos < len {
                    let seg_end = next_segment_end(marks, mark_idx, origin, len);
                    while pos < seg_end {
                        let chunk_end = seg_end.min(pos.saturating_add(ScalePower::SPAN));
                        for row in pos..chunk_end {
                            let [dp, dm] = dm_values::<true>([high[row], high[row - 1], low[row], low[row - 1]]);
                            s = s - s / pf + if plus_mv { dp } else { dm };
                            out[row] = s;
                        }
                        pos = chunk_end;
                        if !within_span_or_zero(s) { return Ok(None); }
                    }
                    if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                        let Some(st) = build_state(pos, make_sums(s), 0.0, 0.0, 0, None, &out, res)? else { return Ok(None); };
                        marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                        mark_idx += 1;
                    }
                }
                return build_state(len, make_sums(s), 0.0, 0.0, 0, None, &out, res);
            }

            let (mut plus, mut minus, mut tr) = (0.0, 0.0, 0.0);
            for row in 1..period.min(len) {
                let (h, l) = (high[row], low[row]);
                let [dp, dm] = dm_values::<true>([h, high[row - 1], l, low[row - 1]]);
                plus += dp;
                minus += dm;
                tr += tr_value([h, l, close[row - 1]]);
                let pos = row + 1;
                if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                    if !sums_within_span(plus, minus, tr) { return Ok(None); }
                    let Some(st) = build_state(pos, [plus, minus, tr], 0.0, 0.0, 0, None, &out, res)? else { return Ok(None); };
                    marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                    mark_idx += 1;
                }
            }
            if !sums_within_span(plus, minus, tr) { return Ok(None); }
            if len <= period { return build_state(len, [plus, minus, tr], 0.0, 0.0, 0, None, &out, res); }

            match line {
                DirectionalLine::PlusIndicator | DirectionalLine::MinusIndicator => {
                    let is_plus = matches!(line, DirectionalLine::PlusIndicator);
                    let mut pos = period;
                    while pos < len {
                        let seg_end = next_segment_end(marks, mark_idx, origin, len);
                        while pos < seg_end {
                            let chunk_end = seg_end.min(pos.saturating_add(ScalePower::SPAN));
                            for (offset, dst) in out[pos..chunk_end].iter_mut().enumerate() {
                                let row = pos + offset;
                                let h = step_directional_sums(high, low, close, row, pf, &mut plus, &mut minus, &mut tr);
                                let s = ScaledState::plain([plus, minus, tr]);
                                *dst = if is_plus { di_read::<0>(s, period, h) } else { di_read::<1>(s, period, h) };
                            }
                            pos = chunk_end;
                            if !sums_within_span(plus, minus, tr) { return Ok(None); }
                        }
                        if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                            let Some(st) = build_state(pos, [plus, minus, tr], 0.0, 0.0, 0, None, &out, res)? else { return Ok(None); };
                            marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                            mark_idx += 1;
                        }
                    }
                    build_state(len, [plus, minus, tr], 0.0, 0.0, 0, None, &out, res)
                }
                DirectionalLine::Dx => {
                    let (mut dx, mut pos) = (0.0, period);
                    while pos < len {
                        let seg_end = next_segment_end(marks, mark_idx, origin, len);
                        while pos < seg_end {
                            let chunk_end = seg_end.min(pos.saturating_add(ScalePower::SPAN));
                            for (offset, dst) in out[pos..chunk_end].iter_mut().enumerate() {
                                let row = pos + offset;
                                let h = step_directional_sums(high, low, close, row, pf, &mut plus, &mut minus, &mut tr);
                                dx = dx_read(ScaledState::plain([plus, minus, tr]), h).unwrap_or(dx);
                                *dst = dx;
                            }
                            pos = chunk_end;
                            if !sums_within_span(plus, minus, tr) { return Ok(None); }
                        }
                        if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                            let Some(st) = build_state(pos, [plus, minus, tr], dx, 0.0, 0, None, &out, res)? else { return Ok(None); };
                            marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                            mark_idx += 1;
                        }
                    }
                    build_state(len, [plus, minus, tr], dx, 0.0, 0, None, &out, res)
                }
                DirectionalLine::Adx | DirectionalLine::Adxr => {
                    let (mut adx, mut adx_seen, mut previous_dx) = (0.0, 0usize, None);
                    let adx_seed_target = period.checked_mul(2);
                    let adx_seed_end = adx_seed_target.map_or(len, |v| v.min(len));
                    let mut pos = period;
                    while pos < adx_seed_end {
                        let seg_end = next_segment_end(marks, mark_idx, origin, adx_seed_end);
                        while pos < seg_end {
                            let chunk_end = seg_end.min(pos.saturating_add(ScalePower::SPAN));
                            for row in pos..chunk_end {
                                let h = step_directional_sums(high, low, close, row, pf, &mut plus, &mut minus, &mut tr);
                                adx_seen += 1;
                                if let Some(d) = dx_read(ScaledState::plain([plus, minus, tr]), h) {
                                    if !d.is_finite() { return Ok(None); }
                                    previous_dx = Some(origin + row);
                                    adx += d;
                                } else if pos_clock {
                                    return Ok(None);
                                }
                            }
                            pos = chunk_end;
                            if !sums_within_span(plus, minus, tr) { return Ok(None); }
                        }
                        if adx_seed_target == Some(pos) {
                            adx /= pf;
                            if !within_span_or_zero(adx) { return Ok(None); }
                            out[pos - 1] = adx;
                        }
                        if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                            let Some(st) = build_state(pos, [plus, minus, tr], 0.0, adx, adx_seen, previous_dx, &out, res)? else {
                                return Ok(None);
                            };
                            marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                            mark_idx += 1;
                        }
                    }

                    let avg = Wilder::new(period);
                    while pos < len {
                        let seg_end = next_segment_end(marks, mark_idx, origin, len);
                        while pos < seg_end {
                            let chunk_end = seg_end.min(pos.saturating_add(ScalePower::SPAN));
                            for (offset, dst) in out[pos..chunk_end].iter_mut().enumerate() {
                                let row = pos + offset;
                                let h = step_directional_sums(high, low, close, row, pf, &mut plus, &mut minus, &mut tr);
                                adx_seen += 1;
                                if let Some(d) = dx_read(ScaledState::plain([plus, minus, tr]), h) {
                                    if !d.is_finite() { return Ok(None); }
                                    previous_dx = Some(origin + row);
                                    adx = avg.plain(adx, d);
                                } else if pos_clock {
                                    return Ok(None);
                                }
                                *dst = adx;
                            }
                            pos = chunk_end;
                            if !sums_within_span(plus, minus, tr) || !within_span_or_zero(adx) {
                                return Ok(None);
                            }
                        }
                        if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                            let Some(st) = build_state(pos, [plus, minus, tr], 0.0, adx, adx_seen, previous_dx, &out, res)? else {
                                return Ok(None);
                            };
                            marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                            mark_idx += 1;
                        }
                    }

                    let end = build_state(len, [plus, minus, tr], 0.0, adx, adx_seen, previous_dx, &out, res)?;
                    if is_adxr && end.is_some() {
                        let adxr_start = period.saturating_mul(3).saturating_sub(2);
                        if len > adxr_start {
                            let lag = period - 1;
                            for row in (adxr_start..len).rev() {
                                out[row] = (out[row] + out[row - lag]) / 2.0;
                            }
                        }
                    }
                    Ok(end)
                }
                DirectionalLine::PlusMovement | DirectionalLine::MinusMovement => unreachable!(),
            }
        })();

        finish_dense_capture(run, out, marks_out, len, lookback, res)
    }

    pub(super) fn capture_dense_sar(
        &self,
        acceleration: f64,
        maximum: f64,
        request: &CaptureRequest<'_>,
        origin: usize,
        len: usize,
        res: &mut MemoryReservation,
    ) -> Result<Option<IndicatorCapture>> {
        let cols = request.input.columns;
        if cols.len() != 2
            || maximum >= 1.0
            || !cols.iter().all(|c| is_dense_float(c) && c.input_fact().is_bounded())
        {
            return Ok(None);
        }
        let (Some(high), Some(low)) = (cols[0].as_f64(), cols[1].as_f64()) else { return Ok(None); };

        let mut marks_out = HeldVec::try_alloc(request.marks.len(), res, MARKS_ROLE)?;
        let mut out = alloc_filled(res, len, 0.0, CAPTURE_ROLE)?;
        let marks = request.marks;

        let build_activity = |pos: usize, words: &[f64; Parabolic::WORDS]| {
            let cursor = IndicatorCursor {
                history_start: origin, next_row: origin + pos, last_observation: Some(origin + pos - 1),
            };
            let at = |i| words[i];
            let reader = Words { at: &at, start: 0, len: words.len() };
            let activity = Activity::read(&self.kernel, reader, cursor)?;
            Some(self.assemble(cursor, Body::Activity(Box::new(activity))))
        };
        let build_first_state = || {
            let mut words = [0.0_f64; Parabolic::WORDS];
            words[0] = 1.0;
            words[1] = high[0];
            words[2] = low[0];
            build_activity(1, &words)
        };
        let build_sar_state = |pos: usize, state: [f64; 6]| {
            let mut words = [0.0_f64; Parabolic::WORDS];
            words[0] = 2.0;
            words[1..7].copy_from_slice(&state);
            build_activity(pos, &words)
        };

        let run = (|| -> Result<Option<IndicatorState>> {
            let mut mark_idx = 0usize;
            if mark_idx < marks.len() && marks[mark_idx].0 == origin + 1 {
                let Some(st) = build_first_state() else { return Ok(None); };
                marks_out.try_push((origin + 1, st), res, MARKS_ROLE)?;
                mark_idx += 1;
            }
            if len == 1 { return Ok(build_first_state()); }

            let af_init = acceleration.min(maximum);
            let (diff_p, diff_m) = (high[1] - high[0], low[0] - low[1]);
            let minus_dm1 = if diff_m > 0.0 && diff_p < diff_m { diff_m } else { 0.0 };
            let mut is_long = !(minus_dm1 > 0.0);
            let mut af = af_init;
            let (mut ep, mut sar) = if is_long { (high[1], low[0]) } else { (low[1], high[0]) };
            let (mut prev_high, mut prev_low) = (high[1], low[1]);

            let mut pos = 1usize;
            while pos < len {
                let seg_end = next_segment_end(marks, mark_idx, origin, len);
                for i in pos..seg_end {
                    let (new_high, new_low) = (high[i], low[i]);
                    let reverses = if is_long { new_low <= sar } else { new_high >= sar };
                    let next_long = is_long ^ reverses;
                    let (previous, current, extreme) = if next_long {
                        (prev_low, new_low, new_high)
                    } else {
                        (prev_high, new_high, new_low)
                    };
                    if reverses {
                        sar = sar_limit_proven(ep, previous, current, next_long);
                        af = af_init;
                        ep = extreme;
                    } else if if next_long { extreme > ep } else { extreme < ep } {
                        ep = extreme;
                        af = (af + af_init).min(maximum);
                    }
                    let next = sar_limit_proven(ema_blend_plain(sar, ep, af), previous, current, next_long);
                    out[i] = sar;
                    is_long = next_long;
                    sar = next;
                    prev_high = new_high;
                    prev_low = new_low;
                }
                pos = seg_end;
                if !sar.is_finite() || !ep.is_finite() || !af.is_finite() { return Ok(None); }
                if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                    let state = [f64::from(is_long), af, ep, sar, prev_high, prev_low];
                    let Some(st) = build_sar_state(pos, state) else { return Ok(None); };
                    marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                    mark_idx += 1;
                }
            }
            Ok(build_sar_state(len, [f64::from(is_long), af, ep, sar, prev_high, prev_low]))
        })();

        finish_dense_capture(run, out, marks_out, len, 1, res)
    }
}
