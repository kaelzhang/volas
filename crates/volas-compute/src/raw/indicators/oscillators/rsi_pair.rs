//! Two RSI series share one publication schedule and the existing GainLoss owner.

#[cfg(test)]
use super::{GainLoss, smoothing};
#[cfg(test)]
use crate::pass::StateSink;
/// Compute two seeded RSI series together; the caller owns any composite tail words.
/// Short or invalid seeds retain the ordinary component-pass fallback.
#[cfg(test)]
pub(crate) fn rsi_pair_pass<const BOUNDED: bool, S: StateSink>(close: &[f64], streak: &[f64], rp: usize, sp: usize, states: &mut S, tail: impl Fn(usize, &mut Vec<f64>)) -> Option<(Vec<f64>, Vec<f64>)> {
    let n = close.len();
    let seed = rp.max(sp);
    if !S::CAPTURE || rp == 0 || sp == 0 || n.saturating_sub(seed) <= 1 { return None; }
    let mut left = GainLoss::seed(close, rp);
    let mut right = GainLoss::seed(streak, sp);
    let resident = states.resident_bytes();
    let mut a = crate::pass::scratch(states, n, resident)?;
    let mut b = crate::pass::scratch(states, n, resident + a.capacity() as u128 * 8)?;
    a.resize(n, f64::NAN);
    b.resize(n, f64::NAN);
    a[rp] = left.rsi::<BOUNDED>();
    b[sp] = right.rsi::<true>();
    advance::<BOUNDED>(close, &mut a, rp, seed, &mut left);
    advance::<true>(streak, &mut b, sp, seed, &mut right);
    let avg_left = smoothing::Wilder::new(rp);
    let avg_right = smoothing::Wilder::new(sp);
    states.with_resident((a.capacity() as u128 + b.capacity() as u128) * 8, |states| {
        states.record_sized(seed, n, 2 * super::RSI_STATE + 1, |out| { left.append_state(out); right.append_state(out); tail(seed + 1, out); });
        let mut from = seed + 1;
        while from < n {
            let end = states.next_end(from + 1, n);
            left.walk::<BOUNDED>(avg_left, &close[from - 1..end], |i, pair| a[from + i] = pair.rsi::<BOUNDED>());
            right.walk::<true>(avg_right, &streak[from - 1..end], |i, pair| b[from + i] = pair.rsi::<true>());
            states.record_sized(end - 1, n, 2 * super::RSI_STATE + 1, |out| { left.append_state(out); right.append_state(out); tail(end, out); });
            from = end;
        }
    });
    Some((a, b))
}

#[cfg(test)]
fn advance<const BOUNDED: bool>(data: &[f64], out: &mut [f64], period: usize, end: usize, pair: &mut GainLoss) {
    let avg = smoothing::Wilder::new(period);
    pair.walk::<BOUNDED>(avg, &data[period..=end], |i, pair| out[period + 1 + i] = pair.rsi::<BOUNDED>());
}
