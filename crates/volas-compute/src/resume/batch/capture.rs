//! Checkpoint capture execution and dense single-pass / finite-tail fast paths.

use super::super::{
    invalid_state, mavp,
    pipeline::{Pipeline, PipelineSpec},
    Activity, Body, IndicatorCodec, IndicatorCursor, IndicatorKernel, IndicatorState, StageState,
    Window, Words,
};
use super::{CapturePlan, CaptureRequest, IndicatorCapture};
use crate::buf::{
    alloc_filled, bool_column_from_vec, drop_vec, f64_column_from_vec, missing_prefix_validity,
    HeldVec, LazyValidity,
};
use crate::missing::{dense_seed_ordinary, is_dense_float, is_dense_within_band};
use crate::raw::indicators::{kama_sc, MaKind, RecursiveKind};
use crate::raw::smoothing::{ema_blend_plain, ema_identity, ema_k, SmoothingCodec, Stage, Wilder};
use volas_core::budget::{try_alloc_exact_vec, MemoryReservation};
use volas_core::{Column, DType, PhysicalRow, Reduction, Result};
use volas_numeric::exact::Csum;
use volas_numeric::ieee::near_decay;
use volas_numeric::scale::ScalePower;
use volas_numeric::state_words::decode_unsigned;

pub(super) const CAPTURE_ROLE: &str = "indicator column bytes";
pub(super) const MARKS_ROLE: &str = "indicator capture marks";
const ORDINARY_SEED_LIMIT: f64 = 1e100;

impl CapturePlan<'_> {
    pub(super) fn capture_in(self, res: &mut MemoryReservation) -> Result<IndicatorCapture> {
        let request = self.request;
        let origin = request.input.origin.0;
        let row_start = request.rows.start.0;
        let row_end = request.rows.end.0;
        let out_len = row_end - row_start;
        let local_rows = (row_start - origin)..(row_end - origin);

        if let IndicatorKernel::TtmSqueeze { period, bb_mult, kc_mult, on } = self.codec.kernel {
            let marks_out = HeldVec::try_alloc(request.marks.len(), res, MARKS_ROLE)?;
            return self.codec.capture_ttm_squeeze(
                request, period, bb_mult, kc_mult, on, marks_out, res,
            );
        }
        if matches!(self.codec.kernel, IndicatorKernel::Mavp { .. })
            && request.initial.is_none_or(|s| matches!(s.body, Body::MavpCovered(_)))
        {
            let marks_out = HeldVec::try_alloc(request.marks.len(), res, MARKS_ROLE)?;
            return self.codec.capture_mavp_covered(request, marks_out, res);
        }
        if let Some(capture) = self.codec.try_dense_capture(&request, res)? {
            return Ok(capture);
        }

        let mut marks_out = HeldVec::try_alloc(request.marks.len(), res, MARKS_ROLE)?;
        let out_dtype = self.codec.output_dtype();
        let mut f64_values = if out_dtype == DType::F64 {
            try_alloc_exact_vec::<f64>(out_len, res, CAPTURE_ROLE)?
        } else { Vec::new() };
        let mut bool_values = if out_dtype == DType::Bool {
            match try_alloc_exact_vec::<bool>(out_len, res, CAPTURE_ROLE) {
                Ok(v) => v,
                Err(err) => { drop_vec(f64_values, res); return Err(err); }
            }
        } else { Vec::new() };
        let mut validity = LazyValidity::new(out_len);

        let step_result = (|| -> Result<IndicatorState> {
            let scalar_tail = PipelineSpec::of(&self.codec.kernel)
                .filter(|spec| spec.can_finish_from_scalar_tail());
            let fresh_mavp_warmup = request.initial.is_some_and(|initial| {
                matches!(&initial.body, Body::MavpWarmup(w) if w.is_empty())
                    && initial.cursor == IndicatorCursor::new(row_start)
            });
            let mut state = if let Some(initial) = request.initial.filter(|_| !fresh_mavp_warmup) {
                CaptureState::Owned(initial.fork_in(res)?)
            } else if let Some(dense) =
                self.codec.dense_mavp(request.input.columns, origin, local_rows.clone(), res)?
            {
                CaptureState::DenseMavp(dense)
            } else if let Some(initial) = request.initial {
                CaptureState::Owned(initial.fork_in(res)?)
            } else if let Some(spec) = scalar_tail {
                let pipeline = Pipeline::start_scalar_capture(spec, out_len, res)?;
                CaptureState::Owned(self.codec.assemble(
                    IndicatorCursor::new(row_start),
                    Body::Pipeline(Box::new(pipeline)),
                ))
            } else {
                CaptureState::Owned(self.codec.start_prefix(row_start, out_len, res)?)
            };

            let mut marks_iter = request.marks.iter().map(|m| m.0).peekable();
            let mut observers: [_; 8] = std::array::from_fn(|slot| {
                request.input.columns.get(slot)
                    .and_then(|column| column.capture_nan_fact(local_rows.clone()))
            });

            for local_row in local_rows {
                let value = state.step(request.input.columns, origin, local_row, res)?;
                for observe in observers.iter_mut().flatten() { observe(local_row); }
                if out_dtype == DType::Bool {
                    bool_values.push(value.is_some_and(super::super::decode_bool_word));
                } else {
                    f64_values.push(value.unwrap_or_default());
                }
                validity.push(value.is_some(), res)?;
                let abs_end = origin + local_row + 1;
                if marks_iter.next_if_eq(&abs_end).is_some() {
                    let mark_state = state.fork_owned(&self.codec, res)?;
                    marks_out.try_push((abs_end, mark_state), res, MARKS_ROLE)?;
                }
            }
            state.into_owned(&self.codec, res)
        })();
        let end = match step_result {
            Ok(end) => end,
            Err(err) => {
                drop_vec(f64_values, res);
                drop_vec(bool_values, res);
                let _ = validity.finish(res);
                return Err(err);
            }
        };
        let validity = match validity.finish(res) {
            Ok(v) => v,
            Err(err) => { drop_vec(f64_values, res); drop_vec(bool_values, res); return Err(err); }
        };
        let values = if out_dtype == DType::Bool {
            drop_vec(f64_values, res);
            bool_column_from_vec(bool_values, validity, res, CAPTURE_ROLE)?
        } else {
            drop_vec(bool_values, res);
            f64_column_from_vec(f64_values, validity, res, CAPTURE_ROLE)?
        };
        Ok(IndicatorCapture { values, end, marks: marks_out })
    }
}

impl IndicatorCodec {
    fn try_dense_capture(
        &self,
        request: &CaptureRequest<'_>,
        res: &mut MemoryReservation,
    ) -> Result<Option<IndicatorCapture>> {
        if request.initial.is_some() {
            return Ok(None);
        }
        let origin = request.input.origin.0;
        let len = request.input.columns.first().map_or(0, |c| c.len());
        if len == 0 || request.rows.start.0 != origin || request.rows.end.0 != origin + len {
            return Ok(None);
        }

        // Tier 2: fused single-pass dense capture for recursive smoothers, MACD, KAMA,
        // GainLoss (RSI/CMO), Volatility (ATR/NATR), Directional, and Parabolic SAR.
        if let Some(codec) = self.kernel.dense_smoothing() {
            return self.capture_dense_smoothing(codec, request, origin, len, res);
        }
        if let IndicatorKernel::Macd { fast, slow, signal, histogram } = self.kernel {
            return self.capture_dense_macd(fast, slow, signal, histogram, request, origin, len, res);
        }
        if let IndicatorKernel::MovingAverage(stage) = self.kernel {
            if stage.kind() == MaKind::Recursive(RecursiveKind::Kama) {
                let (period, _) = stage.parameters();
                return self.capture_dense_kama(period, request, origin, len, res);
            }
        }
        if let IndicatorKernel::GainLoss(codec) = self.kernel {
            return self.capture_dense_gain_loss(codec, request, origin, len, res);
        }
        if let IndicatorKernel::Volatility(codec) = self.kernel {
            return self.capture_dense_volatility(codec, request, origin, len, res);
        }
        if let IndicatorKernel::Directional { line, period } = self.kernel {
            return self.capture_dense_directional(line, period, request, origin, len, res);
        }
        if let IndicatorKernel::Sar { acceleration, maximum } = self.kernel {
            return self.capture_dense_sar(acceleration, maximum, request, origin, len, res);
        }

        // Tier 1: non-recursive finite-window batch capture with bounded tail replay.
        if let Some(tail_span) = self.dense_finite_tail_span() {
            return self.capture_dense_finite_window(tail_span, request, origin, len, res);
        }
        Ok(None)
    }

    /// Safe trailing window span for pure non-recursive `Body::Window` kernels whose
    /// checkpoint depends strictly on the trailing `span` observations and `math.seen`.
    fn dense_finite_tail_span(&self) -> Option<usize> {
        match self.kernel {
            IndicatorKernel::MovingAverage(stage) if stage.kind().is_finite() => {
                Some(stage.parameters().0)
            }
            IndicatorKernel::Bollinger { period, .. }
            | IndicatorKernel::CommodityChannel { period }
            | IndicatorKernel::LinearRegression { period, .. }
            | IndicatorKernel::StandardDeviation { period, .. } => Some(period),
            IndicatorKernel::WindowReduction {
                period,
                reduction: Reduction::Sum | Reduction::Mean,
            } => Some(period),
            IndicatorKernel::WindowReduction {
                period,
                reduction:
                    Reduction::Var { ddof } | Reduction::Std { ddof } | Reduction::Sem { ddof },
            } if period > ddof => Some(period),
            _ => None,
        }
    }

    fn capture_dense_finite_window(
        &self,
        tail_span: usize,
        request: &CaptureRequest<'_>,
        origin: usize,
        len: usize,
        res: &mut MemoryReservation,
    ) -> Result<Option<IndicatorCapture>> {
        let row_end = origin + len;
        if len <= tail_span.saturating_add(2)
            || !request.marks.iter().all(|m| m.0 >= row_end - 1)
            || !request
                .input
                .columns
                .iter()
                .all(|c| is_dense_float(c) && c.input_fact().is_bounded())
        {
            return Ok(None);
        }
        let Some(budget) = res.budget() else {
            return Ok(None);
        };
        let Some(values) = self.contiguous_column(request.input.columns, origin, &budget)? else {
            return Ok(None);
        };
        let tail_len = tail_span.saturating_add(1).min(len);
        let tail_start = len - tail_len;
        let mut marks_out = HeldVec::try_alloc(request.marks.len(), res, MARKS_ROLE)?;
        let mut state = self.start_prefix(origin + tail_start, len, res)?;
        let mut marks_iter = request.marks.iter().map(|m| m.0).peekable();
        for local_row in tail_start..len {
            state.step_columns(request.input.columns, origin, local_row, res)?;
            let abs_end = origin + local_row + 1;
            if marks_iter.next_if_eq(&abs_end).is_some() {
                let mut mark_state = state.fork_in(res)?;
                mark_state.adjust_dense_tail_history(origin, abs_end - origin);
                marks_out.try_push((abs_end, mark_state), res, MARKS_ROLE)?;
            }
        }
        state.adjust_dense_tail_history(origin, len);
        Ok(Some(IndicatorCapture { values, end: state, marks: marks_out }))
    }

    fn capture_dense_smoothing(
        &self,
        codec: SmoothingCodec,
        request: &CaptureRequest<'_>,
        origin: usize,
        len: usize,
        res: &mut MemoryReservation,
    ) -> Result<Option<IndicatorCapture>> {
        let (tag, period) = codec.parameters();
        let wilder = tag == 2;
        let column = request.input.columns[0];
        let Some(data) = column.as_f64() else {
            return Ok(None);
        };
        if !is_dense_within_band(column) || !dense_seed_ordinary(data, period) {
            return Ok(None);
        }

        let mut marks_out = HeldVec::try_alloc(request.marks.len(), res, MARKS_ROLE)?;
        let mut out = alloc_filled(res, len, 0.0, CAPTURE_ROLE)?;
        let marks = request.marks;
        let make_state =
            |pos: usize, sum: f64, value: f64, res: &mut MemoryReservation| -> Result<IndicatorState> {
                let abs_row = origin + pos - 1;
                let stage = if wilder {
                    Stage::dense_smma(period, abs_row, pos, sum, value)
                } else {
                    Stage::dense_ema(period, abs_row, pos, sum, value)
                };
                let cursor = IndicatorCursor {
                    history_start: origin,
                    next_row: origin + pos,
                    last_observation: Some(abs_row),
                };
                Ok(self.assemble(
                    cursor,
                    Body::Stage(Box::new(StageState::smooth([stage; 6], res)?)),
                ))
            };

        let run = (|| -> Result<Option<IndicatorState>> {
            let mut mark_idx = 0usize;
            if period == 1 {
                let mut pos = 0usize;
                while pos < len {
                    let seg_end = next_segment_end(marks, mark_idx, origin, len);
                    if wilder {
                        out[pos..seg_end].copy_from_slice(&data[pos..seg_end]);
                    } else {
                        for i in pos..seg_end {
                            out[i] = ema_identity(data[i]);
                        }
                    }
                    pos = seg_end;
                    if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                        let st = make_state(pos, 0.0, out[pos - 1], res)?;
                        marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                        mark_idx += 1;
                    }
                }
                return Ok(Some(make_state(len, 0.0, out[len - 1], res)?));
            }

            let (mut sum, mut prev, mut smallest) = (0.0, 0.0, f64::INFINITY);
            let seed_end = period.min(len);
            for (local_row, &x) in data.iter().enumerate().take(seed_end) {
                sum += x;
                if !seed_sum_ordinary(sum) {
                    return Ok(None);
                }
                let observed = local_row + 1;
                if observed == period {
                    prev = sum / period as f64;
                    if !prev.is_finite() || !ScalePower::ordinary_input(prev) {
                        return Ok(None);
                    }
                    smallest = prev.abs();
                    out[local_row] = prev;
                }
                if mark_idx < marks.len() && marks[mark_idx].0 == origin + observed {
                    let st = make_state(observed, sum, prev, res)?;
                    marks_out.try_push((origin + observed, st), res, MARKS_ROLE)?;
                    mark_idx += 1;
                }
            }

            let mut pos = seed_end;
            let factor = ema_k(period);
            let avg = Wilder::new(period);
            while pos < len {
                let seg_end = next_segment_end(marks, mark_idx, origin, len);
                if wilder {
                    for i in pos..seg_end {
                        prev = avg.plain(prev, data[i]);
                        let mag = prev.abs();
                        if mag < smallest { smallest = mag; }
                        out[i] = prev;
                    }
                } else {
                    for i in pos..seg_end {
                        prev = ema_blend_plain(prev, data[i], factor);
                        let mag = prev.abs();
                        if mag < smallest { smallest = mag; }
                        out[i] = prev;
                    }
                }
                pos = seg_end;
                if !prev.is_finite() || !ScalePower::ordinary_input(smallest) {
                    return Ok(None);
                }
                if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                    let st = make_state(pos, 0.0, prev, res)?;
                    marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                    mark_idx += 1;
                }
            }
            Ok(Some(make_state(len, sum, prev, res)?))
        })();

        finish_dense_capture(run, out, marks_out, len, period - 1, res)
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_dense_macd(
        &self,
        fast: usize,
        slow: usize,
        signal: Option<usize>,
        histogram: bool,
        request: &CaptureRequest<'_>,
        origin: usize,
        len: usize,
        res: &mut MemoryReservation,
    ) -> Result<Option<IndicatorCapture>> {
        let column = request.input.columns[0];
        let Some(data) = column.as_f64() else {
            return Ok(None);
        };
        let lookback = (slow - 1).saturating_add(signal.map_or(0, |p| p - 1));
        if !is_dense_within_band(column)
            || !dense_seed_ordinary(data, lookback.saturating_add(1))
        {
            return Ok(None);
        }

        let mut marks_out = HeldVec::try_alloc(request.marks.len(), res, MARKS_ROLE)?;
        let mut out = alloc_filled(res, len, 0.0, CAPTURE_ROLE)?;
        let marks = request.marks;

        let build_state = |pos: usize, f_leg: &EmaLeg, s_leg: &EmaLeg, sig_sum: f64, sig: f64| {
            let abs_row = origin + pos - 1;
            let fast_stage = Stage::dense_ema(fast, abs_row, pos, f_leg.sum, f_leg.val);
            let slow_stage = Stage::dense_ema(slow, abs_row, pos, s_leg.sum, s_leg.val);
            let signal_stage = signal.map(|sp| {
                if pos < slow {
                    Stage::periodic(SmoothingCodec::ema(sp))
                } else {
                    Stage::dense_ema(sp, abs_row, pos - slow + 1, sig_sum, sig)
                }
            });
            let mut words = [0.0_f64; 3 * Stage::WORDS];
            fast_stage.write(&mut words[..Stage::WORDS]);
            slow_stage.write(&mut words[Stage::WORDS..2 * Stage::WORDS]);
            if let Some(stage) = signal_stage {
                stage.write(&mut words[2 * Stage::WORDS..]);
            }
            let cursor = IndicatorCursor {
                history_start: origin,
                next_row: origin + pos,
                last_observation: Some(abs_row),
            };
            let at = |i| words[i];
            let reader = Words { at: &at, start: 0, len: words.len() };
            let activity = Activity::read(&self.kernel, reader, cursor)?;
            Some(self.assemble(cursor, Body::Activity(Box::new(activity))))
        };

        let run = (|| -> Result<Option<IndicatorState>> {
            let mut mark_idx = 0usize;
            let mut f_leg = EmaLeg::new(fast);
            let mut s_leg = EmaLeg::new(slow);
            let ksig = signal.map_or(0.0, ema_k);
            let (mut sig_sum, mut sig, mut min_sig) = (0.0, 0.0, f64::INFINITY);

            let steady_start = lookback.saturating_add(1).min(len);
            for (local_row, &x) in data.iter().enumerate().take(steady_start) {
                let observed = local_row + 1;
                if !f_leg.step_warmup(observed, x) || !s_leg.step_warmup(observed, x) {
                    return Ok(None);
                }
                if observed >= slow {
                    let line = f_leg.val - s_leg.val;
                    if !line.is_finite() {
                        return Ok(None);
                    }
                    if let Some(sp) = signal {
                        let sig_obs = observed - slow + 1;
                        if sp == 1 {
                            sig = ema_identity(line);
                            out[local_row] = if histogram { line - sig } else { sig };
                        } else {
                            if line.abs() > ORDINARY_SEED_LIMIT || near_decay(line) {
                                return Ok(None);
                            }
                            sig_sum += line;
                            if !seed_sum_ordinary(sig_sum) {
                                return Ok(None);
                            }
                            if sig_obs == sp {
                                sig = sig_sum / sp as f64;
                                if !sig.is_finite() || !ScalePower::ordinary_input(sig) {
                                    return Ok(None);
                                }
                                min_sig = sig.abs();
                                out[local_row] = if histogram { line - sig } else { sig };
                            }
                        }
                    } else {
                        out[local_row] = line;
                    }
                }
                if mark_idx < marks.len() && marks[mark_idx].0 == origin + observed {
                    let Some(st) = build_state(observed, &f_leg, &s_leg, sig_sum, sig) else {
                        return Ok(None);
                    };
                    marks_out.try_push((origin + observed, st), res, MARKS_ROLE)?;
                    mark_idx += 1;
                }
            }

            let mut pos = steady_start;
            let (fast_rec, slow_rec) = (fast > 1, slow > 1);
            let (kf, ks) = (f_leg.k, s_leg.k);
            let (mut pf, mut min_pf) = (f_leg.val, f_leg.min_abs);
            let (mut ps, mut min_ps) = (s_leg.val, s_leg.min_abs);
            while pos < len {
                let seg_end = next_segment_end(marks, mark_idx, origin, len);
                let mut bad = false;
                for i in pos..seg_end {
                    let x = data[i];
                    pf = if fast_rec { ema_blend_plain(pf, x, kf) } else { ema_identity(x) };
                    ps = if slow_rec { ema_blend_plain(ps, x, ks) } else { ema_identity(x) };
                    let (af, as_) = (pf.abs(), ps.abs());
                    if af < min_pf { min_pf = af; }
                    if as_ < min_ps { min_ps = as_; }
                    let line = pf - ps;
                    if !line.is_finite() {
                        bad = true;
                        break;
                    }
                    out[i] = match signal {
                        None => line,
                        Some(1) => {
                            sig = ema_identity(line);
                            if histogram { line - sig } else { sig }
                        }
                        Some(_) => {
                            if near_decay(line) {
                                bad = true;
                                break;
                            }
                            sig = ema_blend_plain(sig, line, ksig);
                            let ag = sig.abs();
                            if ag < min_sig { min_sig = ag; }
                            if histogram { line - sig } else { sig }
                        }
                    };
                }
                pos = seg_end;
                let sig_ok = match signal {
                    None => true,
                    Some(1) => sig.is_finite(),
                    Some(_) => sig.is_finite() && ScalePower::ordinary_input(min_sig),
                };
                if bad
                    || !pf.is_finite()
                    || !ps.is_finite()
                    || (fast_rec && !ScalePower::ordinary_input(min_pf))
                    || (slow_rec && !ScalePower::ordinary_input(min_ps))
                    || !sig_ok
                {
                    return Ok(None);
                }
                f_leg.val = pf;
                s_leg.val = ps;
                if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                    let Some(st) = build_state(pos, &f_leg, &s_leg, sig_sum, sig) else {
                        return Ok(None);
                    };
                    marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                    mark_idx += 1;
                }
            }
            f_leg.val = pf;
            s_leg.val = ps;
            Ok(build_state(len, &f_leg, &s_leg, sig_sum, sig))
        })();

        finish_dense_capture(run, out, marks_out, len, lookback, res)
    }

    fn capture_dense_kama(
        &self,
        period: usize,
        request: &CaptureRequest<'_>,
        origin: usize,
        len: usize,
        res: &mut MemoryReservation,
    ) -> Result<Option<IndicatorCapture>> {
        let column = request.input.columns[0];
        let Some(data) = column.as_f64() else {
            return Ok(None);
        };
        if !is_dense_within_band(column)
            || !column.input_fact().is_bounded()
            || decode_unsigned((origin + len - 1) as f64) != Some(origin + len - 1)
        {
            return Ok(None);
        }

        let mut marks_out = HeldVec::try_alloc(request.marks.len(), res, MARKS_ROLE)?;
        let mut out = alloc_filled(res, len, 0.0, CAPTURE_ROLE)?;
        let marks = request.marks;
        let build_state =
            |pos: usize, kama: f64, res: &mut MemoryReservation| -> Result<IndicatorState> {
                let win_len = pos.min(period + 1);
                let win_start = pos - win_len;
                let kama_opt = (pos > period).then_some(kama);
                let window = Window::seed_kama_window(
                    period,
                    origin + win_start,
                    pos,
                    &data[win_start..pos],
                    kama_opt,
                    res,
                )?;
                let cursor = IndicatorCursor {
                    history_start: origin,
                    next_row: origin + pos,
                    last_observation: Some(origin + pos - 1),
                };
                Ok(self.assemble(cursor, Body::Window(Box::new(window))))
            };

        let run = (|| -> Result<Option<IndicatorState>> {
            let spill = crate::buf::dynamic_spill(res, "KAMA volatility")?;
            let mut mark_idx = 0usize;
            let warmup_end = period.min(len);
            while mark_idx < marks.len() && marks[mark_idx].0 <= origin + warmup_end {
                let pos = marks[mark_idx].0 - origin;
                let st = build_state(pos, 0.0, res)?;
                marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                mark_idx += 1;
            }

            let mut kama = 0.0;
            if len > period {
                let mut sum_roc1 = Csum::try_of(
                    data[..=period].array_windows().map(|&[a, b]| (b - a).abs()),
                    &spill,
                )
                .map_err(|_| res.spill_refusal_error("KAMA volatility"))?;
                if !sum_roc1.value().is_finite() {
                    return Ok(None);
                }
                let sc = kama_sc(data[period] - data[0], sum_roc1.value());
                kama = ema_blend_plain(data[period - 1], data[period], sc);
                if !kama.is_finite() || near_decay(kama) {
                    return Ok(None);
                }
                out[period] = kama;
                if mark_idx < marks.len() && marks[mark_idx].0 == origin + period + 1 {
                    let st = build_state(period + 1, kama, res)?;
                    marks_out.try_push((origin + period + 1, st), res, MARKS_ROLE)?;
                    mark_idx += 1;
                }

                let mut pos = period + 1;
                while pos < len {
                    let seg_end = next_segment_end(marks, mark_idx, origin, len);
                    for i in pos..seg_end {
                        let leaving = (data[i - period] - data[i - period - 1]).abs();
                        let entering = (data[i] - data[i - 1]).abs();
                        sum_roc1.slide(leaving, entering);
                        if !sum_roc1.is_exact() {
                            sum_roc1 = Csum::try_of(
                                data[i - period..=i].array_windows().map(|&[a, b]| (b - a).abs()),
                                &spill,
                            )
                            .map_err(|_| res.spill_refusal_error("KAMA volatility"))?;
                        }
                        let vol = sum_roc1.value();
                        if !vol.is_finite() {
                            return Ok(None);
                        }
                        let sc = kama_sc(data[i] - data[i - period], vol);
                        kama = ema_blend_plain(kama, data[i], sc);
                        if !kama.is_finite() || near_decay(kama) {
                            return Ok(None);
                        }
                        out[i] = kama;
                    }
                    pos = seg_end;
                    if mark_idx < marks.len() && marks[mark_idx].0 == origin + pos {
                        let st = build_state(pos, kama, res)?;
                        marks_out.try_push((origin + pos, st), res, MARKS_ROLE)?;
                        mark_idx += 1;
                    }
                }
            }
            Ok(Some(build_state(len, kama, res)?))
        })();

        finish_dense_capture(run, out, marks_out, len, period, res)
    }

    fn capture_mavp_covered(
        &self,
        request: CaptureRequest<'_>,
        mut marks_out: HeldVec<(usize, IndicatorState)>,
        res: &mut MemoryReservation,
    ) -> Result<IndicatorCapture> {
        let origin = request.input.origin.0;
        let row_start = request.rows.start.0;
        let row_end = request.rows.end.0;
        let out_len = row_end - row_start;
        let input_end = origin + request.input.columns[0].len();
        let (local_start, local_end) = (row_start - origin, row_end - origin);
        let keep_from = match request.initial {
            Some(initial) if initial.is_mavp_packed() => input_end,
            _ => origin,
        };
        let source = mavp::covered::MavpSource::new(
            request.input.columns[0],
            request.input.columns[1],
            origin..input_end,
            keep_from,
        )?;
        let specs = self.kernel.stage_specs().expect("MAVP stages");
        let mut state = match request.initial {
            Some(initial) => initial.fork_in(res)?,
            None => self.assemble(
                IndicatorCursor::new(row_start),
                Body::MavpCovered(mavp::covered::Covered::new(row_start)),
            ),
        };
        if out_len == 0 {
            let values =
                f64_column_from_vec(Vec::new(), volas_core::Validity::dense(), res, CAPTURE_ROLE)?;
            return Ok(IndicatorCapture { values, end: state, marks: marks_out });
        }
        let mut f64_values = try_alloc_exact_vec::<f64>(out_len, res, CAPTURE_ROLE)?;
        let mut validity = LazyValidity::new(out_len);
        let loop_result = (|| -> Result<()> {
            let mut marks_iter = request.marks.iter().map(|m| m.0).peekable();
            let mut observers: [_; 2] = std::array::from_fn(|slot| {
                request.input.columns[slot].capture_nan_fact(local_start..local_end)
            });
            for row in row_start..row_end {
                let local_row = row - origin;
                let Body::MavpCovered(activity) = &mut state.body else {
                    return Err(invalid_state());
                };
                let (next_cursor, value) =
                    activity.advance(specs, state.cursor, &source, self.options, res)?;
                state.cursor = next_cursor;
                for observe in observers.iter_mut().flatten() {
                    observe(local_row);
                }
                f64_values.push(value.unwrap_or_default());
                validity.push(value.is_some(), res)?;
                let abs_end = row + 1;
                if marks_iter.next_if_eq(&abs_end).is_some() {
                    let forked = state.fork_in(res)?;
                    marks_out.try_push((abs_end, forked), res, MARKS_ROLE)?;
                }
            }
            Ok(())
        })();
        if let Err(err) = loop_result {
            drop_vec(f64_values, res);
            let _ = validity.finish(res);
            return Err(err);
        }
        let validity = match validity.finish(res) {
            Ok(v) => v,
            Err(err) => {
                drop_vec(f64_values, res);
                return Err(err);
            }
        };
        let values = f64_column_from_vec(f64_values, validity, res, CAPTURE_ROLE)?;
        Ok(IndicatorCapture { values, end: state, marks: marks_out })
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_ttm_squeeze(
        &self, request: CaptureRequest<'_>, period: usize, bb_mult: f64, kc_mult: f64, on: bool,
        mut marks_out: HeldVec<(usize, IndicatorState)>, res: &mut MemoryReservation,
    ) -> Result<IndicatorCapture> {
        let (origin, row_start, row_end) = (request.input.origin.0, request.rows.start.0, request.rows.end.0);
        let out_len = row_end - row_start;
        let (local_start, local_end) = (row_start - origin, row_end - origin);
        let history_start = request.initial.map_or(row_start, |initial| initial.cursor.history_start);
        if history_start < origin || history_start > row_start { return Err(invalid_state()); }
        let slice_start = history_start - origin;
        let make_state = |end_row: usize| {
            let mut cursor = IndicatorCursor::new(history_start);
            cursor.next_row = end_row;
            self.assemble(cursor, Body::TtmSqueeze)
        };
        if out_len == 0 {
            let end = match request.initial {
                Some(initial) => initial.fork_in(res)?,
                None => make_state(row_start),
            };
            let values = f64_column_from_vec(Vec::new(), volas_core::Validity::dense(), res, CAPTURE_ROLE)?;
            return Ok(IndicatorCapture { values, end, marks: marks_out });
        }
        let [high, low, close] = [request.input.columns[0], request.input.columns[1], request.input.columns[2]];
        let full_len = high.len();
        let (h_col, l_col, c_col) = if slice_start == 0 && local_end == full_len {
            (high.clone(), low.clone(), close.clone())
        } else {
            (
                high.slice_funded(slice_start, local_end, 0, res)?,
                low.slice_funded(slice_start, local_end, 0, res)?,
                close.slice_funded(slice_start, local_end, 0, res)?,
            )
        };
        let full_out = self.eval_ttm_squeeze_column(
            &h_col, &l_col, &c_col, history_start, period, bb_mult, kc_mult, on, res,
        )?;
        let out_offset = local_start - slice_start;
        let mut f64_values = try_alloc_exact_vec::<f64>(out_len, res, CAPTURE_ROLE)?;
        let mut validity = LazyValidity::new(out_len);
        let fill_result = (|| -> Result<()> {
            for rel_row in out_offset..out_offset + out_len {
                let valid = full_out.is_valid(rel_row);
                f64_values.push(if valid { full_out.get_f64(rel_row) } else { 0.0 });
                validity.push(valid, res)?;
            }
            for mark in request.marks {
                marks_out.try_push((mark.0, make_state(mark.0)), res, MARKS_ROLE)?;
            }
            Ok(())
        })();
        if let Err(err) = fill_result {
            drop_vec(f64_values, res);
            let _ = validity.finish(res);
            return Err(err);
        }
        let validity = match validity.finish(res) {
            Ok(v) => v,
            Err(err) => { drop_vec(f64_values, res); return Err(err); }
        };
        let values = f64_column_from_vec(f64_values, validity, res, CAPTURE_ROLE)?;
        Ok(IndicatorCapture { values, end: make_state(row_end), marks: marks_out })
    }
}

struct EmaLeg { period: usize, k: f64, sum: f64, val: f64, min_abs: f64 }

impl EmaLeg {
    #[inline]
    fn new(period: usize) -> Self {
        Self { period, k: ema_k(period), sum: 0.0, val: 0.0, min_abs: f64::INFINITY }
    }

    #[inline]
    fn step_warmup(&mut self, observed: usize, x: f64) -> bool {
        if self.period == 1 { self.val = ema_identity(x); return true; }
        if observed < self.period {
            self.sum += x;
            seed_sum_ordinary(self.sum)
        } else if observed == self.period {
            self.sum += x;
            self.val = self.sum / self.period as f64;
            self.min_abs = self.val.abs();
            seed_sum_ordinary(self.sum) && self.val.is_finite() && ScalePower::ordinary_input(self.val)
        } else {
            self.val = ema_blend_plain(self.val, x, self.k);
            let mag = self.val.abs();
            if mag < self.min_abs { self.min_abs = mag; }
            self.val.is_finite() && ScalePower::ordinary_input(self.min_abs)
        }
    }
}

pub(super) fn finish_dense_capture(
    run: Result<Option<IndicatorState>>, out: Vec<f64>, marks_out: HeldVec<(usize, IndicatorState)>,
    len: usize, lookback: usize, res: &mut MemoryReservation,
) -> Result<Option<IndicatorCapture>> {
    let end = match run {
        Ok(Some(end)) => end,
        Ok(None) => { drop_vec(out, res); drop(marks_out); return Ok(None); }
        Err(err) => { drop_vec(out, res); drop(marks_out); return Err(err); }
    };
    let validity = missing_prefix_validity(len, lookback.min(len));
    let values = f64_column_from_vec(out, validity, res, CAPTURE_ROLE)?;
    Ok(Some(IndicatorCapture { values, end, marks: marks_out }))
}

#[inline(always)]
fn seed_sum_ordinary(sum: f64) -> bool {
    sum.is_finite() && (sum == 0.0 || sum.is_normal()) && !near_decay(sum) && sum.abs() <= ORDINARY_SEED_LIMIT
}

#[inline(always)]
pub(super) fn next_segment_end(marks: &[PhysicalRow], mark_idx: usize, origin: usize, len: usize) -> usize {
    marks.get(mark_idx).map_or(len, |m| (m.0 - origin).min(len))
}

#[allow(clippy::large_enum_variant, reason = "retain inline storage without an additional heap allocation")]
enum CaptureState<'a> { Owned(IndicatorState), DenseMavp(mavp::DenseEma<'a>) }

impl CaptureState<'_> {
    fn step(&mut self, inputs: &[&Column], origin: usize, row: usize, res: &mut MemoryReservation) -> Result<Option<f64>> {
        match self {
            Self::Owned(state) => state.step_columns(inputs, origin, row, res),
            Self::DenseMavp(state) => Ok(state.step()),
        }
    }

    fn fork_owned(&self, codec: &IndicatorCodec, res: &mut MemoryReservation) -> Result<IndicatorState> {
        match self {
            Self::Owned(state) => state.fork_in(res),
            Self::DenseMavp(state) => {
                let mut words = alloc_filled(res, state.word_len(), 0.0, "indicator state")?;
                state.write(&codec.binding, codec.options, words.as_mut_slice());
                let restored = codec.restore(words.as_slice(), res);
                drop_vec(words, res);
                restored
            }
        }
    }

    fn into_owned(self, codec: &IndicatorCodec, res: &mut MemoryReservation) -> Result<IndicatorState> {
        match self {
            Self::Owned(state) => Ok(state),
            Self::DenseMavp(state) => {
                let cursor = state.cursor();
                Ok(codec.assemble(cursor, state.into_bank(res)?))
            }
        }
    }
}
