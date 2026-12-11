//! Connors RSI: two Wilder pairs, the signed streak and a finite ROC rank window.
use volas_numeric::ieee::finite_parts;

/// CRSI alone owns the signed-streak word after the two RSI continuations.
#[cfg(test)]
fn append_streak(streak: &[f64], end: usize, state: &mut Vec<f64>) { state.push(streak[end - 1]); }

pub(crate) fn streak_next(prior: f64, current: f64, streak: f64) -> f64 {
    if current > prior { if streak > 0.0 { streak + 1.0 } else { 1.0 } }
    else if current < prior { if streak < 0.0 { streak - 1.0 } else { -1.0 } }
    else { 0.0 }
}

#[inline(always)]
#[cfg(test)]
fn rsi_pairs<S: crate::pass::StateSink>(close: &[f64], streak: &[f64], rsi_len: usize, streak_len: usize, rank_len: usize, bounded: bool, states: &mut S) -> (Vec<f64>, Vec<f64>) {
    let resident = states.resident_bytes();
    let (a, rsi_close) = states.with_resident(resident, |states| {
        let mut a = states.child();
        let values = crate::raw::indicators::rsi_pass_with(close, rsi_len, bounded, &mut a);
        (a, values)
    });
    let first = a.resident_bytes().max(rsi_close.capacity() as u128 * 8);
    let (b, rsi_streak) = states.with_resident(resident + first, |states| {
        let mut b = states.child();
        let values = crate::raw::indicators::rsi_pass_with(streak, streak_len, true, &mut b);
        (b, values)
    });
    states.adopt_errors(&[&a, &b]);
    if rank_len > 0 && close.len() > rsi_len.max(streak_len).max(rank_len.saturating_add(1)) {
        states.compose(close.len(), &[&a, &b], 1, |end, s| append_streak(streak, end, s));
    }
    (rsi_close, rsi_streak)
}

// Capturing child arenas are finished before the independent rank loop. Keeping
// their stack frame separate lets that numerical loop use the value-only layout.
#[inline(never)]
#[cfg(test)]
fn captured_rsi_pairs<S: crate::pass::StateSink>(close: &[f64], streak: &[f64], rsi_len: usize, streak_len: usize, rank_len: usize, bounded: bool, states: &mut S) -> (Vec<f64>, Vec<f64>) {
    use super::super::oscillators::rsi_pair_pass;
    if rank_len > 0 && close.len() > rsi_len.max(streak_len).max(rank_len.saturating_add(1)) {
        let tail = |end, out: &mut Vec<f64>| append_streak(streak, end, out);
        let pair = if bounded {
            rsi_pair_pass::<true, S>(close, streak, rsi_len, streak_len, states, tail)
        } else {
            rsi_pair_pass::<false, S>(close, streak, rsi_len, streak_len, states, tail)
        };
        if let Some(pair) = pair {
            return pair;
        }
    }
    rsi_pairs(close, streak, rsi_len, streak_len, rank_len, bounded, states)
}

/// CRSI Connors RSI: `mean( RSI(close, rsi_len), RSI(streak, streak_len),
/// PercentRank(1-period ROC%, rank_len) )`, where `streak` is the signed run length of
/// consecutive up / down closes and PercentRank is the share of the prior `rank_len` ROC
/// values strictly below the current one. Source: Connors Research / TradingView.
#[cfg(test)]
pub fn crsi(close: &[f64], rsi_len: usize, streak_len: usize, rank_len: usize) -> Vec<f64> {
    crsi_pass(close, rsi_len, streak_len, rank_len, &mut ())
}

#[cfg(test)]
#[test]
fn crsi_reports_when_only_one_rsi_line_fits() {
    use crate::pass::ValueSink;
    use volas_core::{VolasError, materialization::{MaterializationPlan, MemoryBudget}};

    let close = [1.0, 2.0, 3.0];
    // The three rank buffers fit. After dropping ratios, the streak and rank
    // leave space for one RSI output, so the second child's error must reach the root.
    let bytes = 3 * size_of_val(&close) as u64;
    let mut plan = MaterializationPlan::new("CRSI working lines", close.len());
    let slot = plan.push_workspace(0, u128::from(bytes));
    let mut admitted = plan.admit(&mut MemoryBudget::with_cap(Some(bytes))).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();

    let result = ValueSink::run(Some(workspace), |sink| {
        let values = crsi_pass(&close, 1, 1, 1, sink);
        assert!(values.is_empty());
        Ok(values)
    });
    assert!(matches!(result, Err(VolasError::Memory(message))
        if message == "cannot reserve 3 CRSI working lines"));
    assert_eq!(crsi(&close, 1, 1, 1)[2], 200.0 / 3.0);
}

/// CRSI batch composition publishes its two Wilder pairs and terminal streak.
#[cfg(test)]
pub fn crsi_pass<S: crate::pass::StateSink>(close: &[f64], rsi_len: usize, streak_len: usize, rank_len: usize, states: &mut S) -> Vec<f64> {
    crsi_pass_with(close, rsi_len, streak_len, rank_len, false, states)
}

/// CRSI batch composition with a recorded price bound for its close RSI.
#[cfg(test)]
pub fn crsi_pass_with<S: crate::pass::StateSink>(close: &[f64], rsi_len: usize, streak_len: usize, rank_len: usize, bounded: bool, states: &mut S) -> Vec<f64> {
    let len = close.len();
    let resident = states.resident_bytes();
    let Some(mut streak) = crate::pass::scratch(states, len, resident) else { return Vec::new(); };
    let streak_bytes = streak.capacity() as u128 * 8;
    let Some(mut ratios) = crate::pass::scratch(states, len, resident + streak_bytes) else { return Vec::new(); };
    let Some(mut prank) = crate::pass::scratch(
        states, len, resident + streak_bytes + ratios.capacity() as u128 * 8,
    ) else { return Vec::new(); };
    if S::CAPTURE {
        if len > 0 { streak.push(0.0); }
        let mut prior = close.first().copied().unwrap_or(0.0);
        let mut previous = 0.0;
        streak.extend(close.iter().skip(1).map(|&current| {
            previous = streak_next(prior, current, previous);
            prior = current;
            previous
        }));
    } else {
        streak.resize(len, 0.0);
        for i in 1..len { streak[i] = streak_next(close[i - 1], close[i], streak[i - 1]); }
    }
    ratios.extend(close.first().map(|_| f64::NAN));
    ratios.extend(close.array_windows().map(|&[previous, current]| current / previous));
    let rank_window = |row, current, history: &[f64]|
        percent_rank(close, row, rank_len, current, history.iter().copied());
    if S::CAPTURE {
        prank.resize((rank_len.saturating_add(1)).min(len), f64::NAN);
        prank.extend(ratios.windows(rank_len.saturating_add(1)).skip(1).enumerate().map(|(i, window)| {
            let (&current, history) = window.split_last().expect("rank window includes current");
            rank_window(rank_len + 1 + i, current, history)
        }));
    } else {
        prank.resize(len, f64::NAN);
        for i in (rank_len.saturating_add(1))..len { prank[i] = rank_window(i, ratios[i], &ratios[i - rank_len..i]); }
    }
    drop(ratios);
    let (rsi_close, rsi_streak) = states.with_resident(streak_bytes + prank.capacity() as u128 * 8, |states| {
        if S::CAPTURE {
            captured_rsi_pairs(close, &streak, rsi_len, streak_len, rank_len, bounded, states)
        } else {
            rsi_pairs(close, &streak, rsi_len, streak_len, rank_len, bounded, states)
        }
    });
    if rsi_close.len() != len || rsi_streak.len() != len {
        return Vec::new();
    }
    for ((rank, a), b) in prank.iter_mut().zip(rsi_close).zip(rsi_streak) {
        *rank = (a + b + *rank) / 3.0;
    }
    prank
}


/// A rounded strict ordering is reliable. Equal projections can conceal
/// different finite ratios, including at zero and infinity.
#[inline(always)]
#[cfg(test)]
fn percent_rank(close: &[f64], row: usize, rank: usize, current: f64, history: impl Iterator<Item = f64>) -> f64 {
    let [p, x] = [close[row - 1], close[row]];
    let below = history.zip(close[row - rank - 1..row].array_windows())
        .filter(|&(prior, &[q, y])| ratio_below(y, q, prior, x, p, current))
        .count();
    below as f64 / rank as f64 * 100.0
}

pub(crate) fn ratio_below(a: f64, b: f64, prior: f64, c: f64, d: f64, current: f64) -> bool {
    prior < current || (prior == current && ratio_tie_below(a, b, c, d, current))
}

#[cold]
#[inline(never)]
fn ratio_tie_below(a: f64, b: f64, c: f64, d: f64, rounded: f64) -> bool {
    let finite_ratio = |num: f64, den: f64| num.is_finite() && den.is_finite() && den != 0.0;
    let (left, right) = (finite_ratio(a, b), finite_ratio(c, d));
    if !left || !right {
        if rounded.is_infinite() {
            return if rounded.is_sign_negative() { !left && right } else { left && !right };
        }
        // An infinite denominator denotes an exact signed zero.
        if rounded == 0.0 {
            return (left && a != 0.0 && (a.is_sign_negative() ^ b.is_sign_negative()))
                || (right && c != 0.0 && !(c.is_sign_negative() ^ d.is_sign_negative()));
        }
        return false;
    }
    let negative_left = a != 0.0 && (a.is_sign_negative() ^ b.is_sign_negative());
    let negative_right = c != 0.0 && (c.is_sign_negative() ^ d.is_sign_negative());
    if negative_left != negative_right { return negative_left; }

    let product = |x, y| {
        let (m, e) = finite_parts(x);
        let (n, f) = finite_parts(y);
        let sig = u128::from(m) * u128::from(n);
        if sig == 0 { return (i32::MIN, 0); }
        let shift = sig.leading_zeros();
        (e + f - shift as i32, sig << shift)
    };
    let (ad, bc) = (product(a, d), product(c, b));
    if negative_left { ad > bc } else { ad < bc }
}

#[cfg(test)]
mod publication_tests {
    use super::*;
    use crate::pass::States;

    fn bits(values: &[f64]) -> Vec<u64> { values.iter().map(|v| v.to_bits()).collect() }
    type Publications = (Option<Vec<u64>>, Option<Vec<u64>>, Vec<(usize, Vec<u64>)>);
    fn words(states: &States) -> Publications {
        (states.after.as_deref().map(bits), states.before.as_deref().map(bits),
            states.points.iter().map(|(end, state)| (end, bits(state))).collect())
    }
    fn sink(marks: &[usize]) -> States {
        States::with_marks(marks.to_vec())
    }

    #[test]
    fn paired_publications_match_independent_rsi_passes_and_full_prefixes() {
        for n in [0, 1, 4, 1100, 4097] {
            for mode in 0..4 {
                let data: Vec<_> = (0..n).map(|i| {
                    if mode == 1 && i < 23 { f64::NAN }
                    else if mode == 2 && (i % 19 == 0 || (490..1050).contains(&i)) { f64::from_bits(0xfff8000000001234) }
                    else if mode == 3 && i == 25 { f64::INFINITY }
                    else { 100.0 + (i as f64 * 0.7).sin() }
                }).collect();
                let streak: Vec<_> = (0..n).map(|i| (i % 5) as f64 - 2.0).collect();
                for origin in [0, 17] {
                    let marks: Vec<_> = (1..n).filter(|end| (origin + end) % 512 == 0).collect();
                    for (rp, sp, rank) in [(0, 0, 0), (1, 1, 1), (3, 2, 100), (2, 3, 100),
                        (1, 1000, 100), (1000, 1, 100), (1000, 1000, 100),
                        (3, 2, 1000), (3, 2, n + 1), (n + 1, 2, 100),
                        (usize::MAX, 2, 100), (2, usize::MAX, 100)].map(std::hint::black_box) {
                        let case = format!("n{n}, mode{mode}, rp{rp}, sp{sp}, rank{rank}, origin{origin}");
                        let mut former = sink(&marks);
                        let expected = rsi_pairs(&data, &streak, rp, sp, rank, false, &mut former);
                        let mut paired = sink(&marks);
                        let actual = captured_rsi_pairs(&data, &streak, rp, sp, rank, false, &mut paired);
                        assert_eq!(bits(&actual.0), bits(&expected.0), "left: {case}");
                        assert_eq!(bits(&actual.1), bits(&expected.1), "right: {case}");
                        assert_eq!(words(&paired), words(&former), "publications: {case}");
                        let mut states = sink(&marks);
                        let actual = crsi_pass(&data, rp, sp, rank, &mut states);
                        assert_eq!(bits(&actual), bits(&crsi(&data, rp, sp, rank)), "CRSI: {case}");
                        for (end, state) in states.points.iter() {
                            let mut prefix = sink(&[]);
                            crsi_pass(&data[..end], rp, sp, rank, &mut prefix);
                            if let Some(after) = prefix.after.as_deref() {
                                assert_eq!(bits(state), bits(after), "prefix{end}: {case}");
                            } else {
                                // A raw RSI pair can be seeded while the finite rank
                                // is still warming; the framing owner retains seed rows.
                                assert!(end <= rp.max(sp) || end <= rank + 1, "unseeded prefix{end}: {case}");
                            }
                        }
                    }
                }
            }
        }
    }
}
