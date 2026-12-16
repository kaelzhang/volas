"""Validate the current cache word format through the frame's pickle loader.

Corrupt the typed mathematical body while retaining the writer's source proof,
covered interval, phase and options. Legitimate edge states still round-trip
and must resume with the same values as a full recomputation.
"""

import numpy as np
import pytest

import volas_rs
from volas import NA, DataFrame
from test.harness.continuation import (
    HILBERT_CORE, KAMA_ACTIVITY, KERNEL, MASS_CASCADE_CURSOR, MAVP_COUNT_OFFSET, MAVP_HEADER,
    MAVP_LANE_INDEX_WORDS, MAVP_RETAINED_COUNT_OFFSET, SMOOTH_SCALE, SMOOTH_SEED_RESIDUAL,
    SMOOTH_STAGE, WINDOW_SUMMARY, compact_smoothing_words, endpoint_with_words, kernel_words,
    mavp_body,
)

N = 60
CLOSE = 100 + np.cumsum(np.random.default_rng(11).standard_normal(N))
NOT_OWN = 'continuation is not its own'


def frame(directive, **columns):
    df = DataFrame({'close': CLOSE, 'high': CLOSE + 1, 'low': CLOSE - 1, **columns})
    df[directive]
    return df


def tampered(df, words):
    """`df`'s pickled state with its first cached column's state words replaced."""
    state = dict(df.__reduce__()[1][0])
    computed = [dict(c) for c in state['computed']]
    endpoint = computed[0]['state']
    computed[0].update(state=endpoint_with_words(endpoint, words), state_before_last=None)
    return {**state, 'computed': computed}


def words_of(df):
    entry = df.__reduce__()[1][0]['computed'][0]
    assert entry['state'] is not None, f"{entry['name']} did not publish typed continuation words"
    return entry['state']['words'].copy()


def one_more(df, **columns):
    row = {'close': [CLOSE[-1] + 0.5], 'high': [CLOSE[-1] + 1.5], 'low': [CLOSE[-1] - 0.5]}
    row.update({k: [v] for k, v in columns.items()})
    return DataFrame(row, index=[len(df)])


def recomputed(df, directive, extra=()):
    fresh = DataFrame({k: df[k].to_numpy() for k in ['close', 'high', 'low', *extra]})
    return fresh[directive].to_numpy()


# --- a TRIMA stage's delayed slide: only the rows contradict it --------------------

TRIMA = 'mavp:2,6,5@close,p'


def test_a_trima_stage_whose_delayed_slide_claims_a_window_its_rows_cannot_fill_is_recomputed():
    df = frame(TRIMA, p=np.full(N, 5.0))
    words = words_of(df)
    observations, lanes = mavp_body(words)
    assert len(observations) == 0
    assert lanes[:MAVP_LANE_INDEX_WORDS].tolist() == [3.0, 0.0]
    assert lanes[MAVP_LANE_INDEX_WORDS] == 5.0
    forged = words.copy()
    _, bad_lanes = mavp_body(forged)
    stage = bad_lanes[MAVP_LANE_INDEX_WORDS:]
    stage[2] = 5.0
    stage[0] = 4.0
    stage[14:18] = [np.inf, 0.0, 0.0, 4.0]
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
        volas_rs._unpickle(tampered(df, forged))
    back = volas_rs._unpickle(tampered(df, words))
    back.append(one_more(df, p=5.0))
    got = back[TRIMA].to_numpy()
    want = recomputed(back, TRIMA, ['p'])
    np.testing.assert_array_equal(got, want)


# --- a recursive variable-period average's shared input tail ------------------------

EMA_MAVP = 'mavp:2,10,1@close,p'


def test_a_mavp_input_tail_shorter_than_its_widest_stage_reads_is_refused():
    df = frame(EMA_MAVP, p=np.full(N, 10.0))
    _, lanes = mavp_body(words_of(df))
    assert lanes[:MAVP_LANE_INDEX_WORDS].tolist() == [8.0, 0.0]
    assert len(lanes) == MAVP_LANE_INDEX_WORDS + SMOOTH_STAGE

    # Seal eight unseeded observations when the physical prefix is discarded.
    warm = DataFrame({'close': [*CLOSE[:8], *([NA] * (N - 8))], 'p': np.full(N, 10.0)})
    warm[EMA_MAVP]
    state = warm.__reduce__()[1][0]
    entry = state['computed'][0]
    prior = entry['state_before_last']
    entry['checkpoint'] = {'kind': 'state', 'binding': prior['binding'], 'state': prior['words']}
    bounded = DataFrame(volas_rs._unpickle(state), window=5, max_lookback=[EMA_MAVP])
    compacted = bounded.__reduce__()[1][0]
    checkpoint = compacted['computed'][0]['checkpoint']
    words = checkpoint['state']
    observations, lanes = mavp_body(words)
    assert compacted['origin'] > 8 and len(lanes) == 0
    assert len(observations) == 8
    np.testing.assert_array_equal(observations[:, 2].view(np.uint64), CLOSE[:8].view(np.uint64))
    volas_rs._unpickle(compacted)

    short = np.concatenate([words[:MAVP_HEADER], observations[2:].ravel()])
    short[MAVP_RETAINED_COUNT_OFFSET] = 6.0
    checkpoint['state'] = short
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.state" of the cached column'):
        volas_rs._unpickle(compacted)


def test_a_mavp_stage_whose_complete_count_is_no_count_is_refused():
    warm = DataFrame({'close': CLOSE[:8], 'p': np.full(8, 10.0)})
    warm[EMA_MAVP]
    # The width-10 stage is still warming up on its eight covered observations.
    words = words_of(warm)
    observations, lanes = mavp_body(words)
    assert len(observations) == len(lanes) == 0
    assert words[MAVP_COUNT_OFFSET:MAVP_COUNT_OFFSET + 2].tolist() == [8.0, 0.0]
    for word in [np.nan, -1.0, 2.5]:
        bad = words.copy()
        bad[MAVP_COUNT_OFFSET] = word
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
            volas_rs._unpickle(tampered(warm, bad))


# --- the slots a line reads, and the complete rows a recursion carries --------------

@pytest.mark.parametrize('word', [np.nan, np.inf, -np.inf])
def test_a_recursive_tail_holding_a_row_that_is_not_complete_is_refused(word):
    df = frame('rsi:5')
    words = words_of(df)
    body = kernel_words(words)
    assert body[0] == 6 and body[2] == 1 and body[3] == CLOSE[-1]
    body[3] = word
    if np.isnan(word):
        # A valid NaN must carry the poisoned activity, never a live gain/loss pair.
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
            volas_rs._unpickle(tampered(df, words))
    else:
        back = volas_rs._unpickle(tampered(df, words))
        np.testing.assert_array_equal(kernel_words(words_of(back)).view(np.uint64), body.view(np.uint64))


def test_a_recursive_tails_warm_up_padding_is_its_own():
    df = DataFrame({'close': CLOSE[:3]})
    df['rsi:5']
    words = words_of(df)
    body = kernel_words(words)
    # Three observed rows, unseeded tag and the last observation. No NaN padding.
    assert body[:4].tolist() == [3.0, 0.0, 0.0, CLOSE[2]]
    back = volas_rs._unpickle(tampered(df, words))
    back.append(DataFrame({'close': CLOSE[3:]}, index=list(range(3, N))))
    np.testing.assert_array_equal(back['rsi:5'].to_numpy(), DataFrame({'close': CLOSE})['rsi:5'].to_numpy())


def test_a_state_reading_fewer_slots_than_its_line_is_refused():
    df = frame('atr:5')
    words = words_of(df)
    body = kernel_words(words)
    assert words[7] == 1.0  # The bound volatility projection is ATR.
    assert body[0] == 1 and body[6] == CLOSE[-1]
    none = words[:KERNEL].copy()
    two = np.delete(words, KERNEL + 6)
    for bad in [none, two]:
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
            volas_rs._unpickle(tampered(df, bad))


def test_an_early_chain_cursor_remains_valid_at_its_own_boundary():
    import pickle

    directive = 'llv:20@(ema:3)'
    closes = np.arange(1., 32.)
    df = DataFrame({'close': closes[:5]})
    df[directive]
    df = pickle.loads(pickle.dumps(df))
    for value in closes[5:]:
        df.append({'close': value})
    np.testing.assert_array_equal(df[directive].to_numpy(), DataFrame({'close': closes})[directive].to_numpy())


@pytest.mark.parametrize(('directive', 'scales'), [
    ('stoch_momentum:1,3', [-2]),
    # The signal stage adds a three-word cursor and the smoothing activity.
    ('stoch_momentum.signal:1,3,2', [-3 - SMOOTH_STAGE - 2, SMOOTH_SCALE - SMOOTH_STAGE]),
    ('tsi:3,3', [1 + stage * SMOOTH_STAGE + SMOOTH_SCALE for stage in range(4)]),
    ('trix:3', [stage * SMOOTH_STAGE + SMOOTH_SCALE for stage in range(3)]),
    ('mass_index:25', [MASS_CASCADE_CURSOR + stage * SMOOTH_STAGE + SMOOTH_SCALE for stage in range(2)]),
    ('kcw:3,2,1', [SMOOTH_STAGE + 10, SMOOTH_SCALE]),
    ('natr:2', [4]),
    ('ppo:3,4,1', [SMOOTH_SCALE, SMOOTH_STAGE + SMOOTH_SCALE]),
    ('ppo:2,3,6', [WINDOW_SUMMARY + 2, KAMA_ACTIVITY + 2 * WINDOW_SUMMARY + 2 * 3 + 1 + 2]),
    ('ppo:1,5,7', [41 + HILBERT_CORE - 2, -2]),  # Hilbert input and adaptive scales
])
def test_a_recursive_ratio_refuses_malformed_checkpoint_scales(directive, scales):
    df = frame(directive)
    words = words_of(df)
    body = kernel_words(words)
    for scale in scales:
        pos = KERNEL + (scale if scale >= 0 else len(body) + scale)
        assert words[pos] == 0.0
        tag = words[pos + 1]
        for invalid in [
            [np.nan, 0.0], [np.inf, 0.0], [-512., 0.0], [1.5, 0.0], [513., 0.0], [2.**32, 0.0],
            [2.**32 - 512., 2.**32 - 1.],  # Canonically encoded exponent -512.
            [4608.0, 2.**30],  # First 512-bit block above 2**62 + 4096.
        ]:
            bad = words.copy()
            bad[pos:pos + 2] = [invalid[0], invalid[1] + tag]
            with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
                volas_rs._unpickle(tampered(df, bad))


@pytest.mark.parametrize(('directive', 'scale_slot', 'tail_kind', 'expected'), [
    ('natr:2', 4, 'flat', 0.0),
    ('kcw:3,2,1', SMOOTH_STAGE + 10, 'flat', 0.0),
    ('ppo:3,4,1', SMOOTH_STAGE + SMOOTH_SCALE, 'zero', float('inf')),
])
def test_a_maximum_scale_recursive_ratio_appends_exact_values(directive, scale_slot, tail_kind, expected):
    """A crafted checkpoint carrying the maximum decay scale appends exact values.

    Deterministic O(1) shift/conversion work bounds are enforced in Rust
    (`volas_numeric::ieee` and `volas_numeric::scale`).
    """
    df = frame(directive)
    words = words_of(df)
    body = kernel_words(words)
    if directive.startswith('ppo:'):
        np.testing.assert_array_equal(body[scale_slot:scale_slot + 2], [0.0, 2.**32])
        body[scale_slot - 1] = 2.**-512  # normalized live smoothing value
        tag = 2.**32
    else:
        np.testing.assert_array_equal(body[scale_slot:scale_slot + 2], [0.0, 0.0])
        tag = 0.0
    body[scale_slot:scale_slot + 2] = [4096.0, 2.**30 + tag]
    back = volas_rs._unpickle(tampered(df, words))

    rows = 16
    if tail_kind == 'flat':
        price = np.full(rows, float(CLOSE[-1]))
        tail = DataFrame({'close': price, 'high': price, 'low': price}, index=list(range(N, N + rows)))
    else:
        zeros = np.zeros(rows)
        tail = DataFrame({'close': zeros, 'high': zeros, 'low': zeros}, index=list(range(N, N + rows)))

    back.append(tail)
    got = back[directive].to_numpy()[N:]
    np.testing.assert_array_equal(got, np.full(rows, expected))


def test_a_maximum_scale_trix_scale_switch_row_is_exact():
    df = frame('trix:3')
    words = words_of(df)
    # The third EMA's carried value is the denominator for the next TRIX row.
    pos = KERNEL + 2 * SMOOTH_STAGE + SMOOTH_SCALE
    np.testing.assert_array_equal(words[pos:pos + 2], [0.0, 2.**32])
    words[pos - 1] = 2.**-512
    words[pos:pos + 2] = [4096.0, 2.**30 + 2.**32]
    back = volas_rs._unpickle(tampered(df, words))
    back.append(one_more(df))
    got = back['trix:3'].to_numpy()[-1]
    assert got == float('inf')


def test_adaptive_ppo_refuses_dual_or_pre_seed_decay_scale():
    kama_df = frame('ppo:2,3,6')
    kama_words = words_of(kama_df)
    kama = kernel_words(kama_words)
    # KAMA(2) has a three-row ring; the next stage is KAMA(3).
    slow = WINDOW_SUMMARY + KAMA_ACTIVITY + 2 * 3 + 1
    decay = slow + WINDOW_SUMMARY + 2
    assert kama[slow] == 4.0 and kama[decay] == 0.0
    kama[slow + WINDOW_SUMMARY] = 0.0  # no live average
    kama[decay] = 512.0
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
        volas_rs._unpickle(tampered(kama_df, kama_words))

    df = frame('ppo:1,5,7')
    words = words_of(df)
    body = kernel_words(words)
    # The identity leg's one-row window is followed by the Hilbert activity.
    slow_start = WINDOW_SUMMARY + 3
    mama_scale = -2
    assert body[slow_start] == 33.0 and body[mama_scale] == 0.0
    dual = np.append(words, [512.0, 0.0])
    kernel_words(dual)[mama_scale - 2:mama_scale] = [2.**32 - 64., 2.**32 - 1.]
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
        volas_rs._unpickle(tampered(df, dual))

    pre_seed = words.copy()
    bad = kernel_words(pre_seed)
    bad[slow_start] = 5.0
    bad[mama_scale] = 512.0
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
        volas_rs._unpickle(tampered(df, pre_seed))


@pytest.mark.parametrize(('directive', 'max_exp', 'min_exp'), [
    ('ema:5', 1088, -1127),
    ('trix:5', 2115, -2253),
])
def test_a_seeding_stage_refuses_malformed_seed_residual(directive, max_exp, min_exp):
    df = DataFrame({'close': CLOSE[:3]})
    df[directive]
    words = words_of(df)
    if directive.startswith('ema:'):
        body = compact_smoothing_words(words)
        residual_offset = SMOOTH_SEED_RESIDUAL - 4
        assert body[:2].tolist() == [2.0, 0.0]
    else:
        body = kernel_words(words)
        residual_offset = SMOOTH_SEED_RESIDUAL
        assert body[0] == 0.0 and body[4:6].tolist() == [2.0, 0.0]
    assert body[residual_offset:residual_offset + 3].tolist() == [0.0, 0.0, 0.0]
    volas_rs._unpickle(tampered(df, words))
    for invalid in [
        [np.nan, 0.0, 0.0],
        [np.inf, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.0, 0.0],
        [1.0, 1.5, 0.0],
        [1.0, float(max_exp + 1), 0.0],
        [1.0, 2.**32 + float(min_exp - 1), 2.**32 - 1.0],
    ]:
        bad = words.copy()
        bad_body = compact_smoothing_words(bad) if directive.startswith('ema:') else kernel_words(bad)
        bad_body[residual_offset:residual_offset + 3] = invalid
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
            volas_rs._unpickle(tampered(df, bad))
