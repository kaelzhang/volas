"""Carried states a pickle hands back that are not the frame's own.

A cached column's continuation is `[kernel_len, reach, slots_mask, complete_count,
scratch_stride, seed_origin, kernel..., tails..., scratch...]`. What reads only the words
themselves — the slots a line reads, the complete rows its recursion carries, the
shape of a variable-period average's stages — is checked by ``_unpickle``: a state that
is not the line's own is a ``ValueError`` naming the field. What only the rows can
contradict is checked by the step that meets them: it declines, and the column is
recomputed from the rows the frame holds — never a panic, never a wrong value.
"""

import numpy as np
import pytest

import volas_rs
from volas import DataFrame

N = 60
CLOSE = 100 + np.cumsum(np.random.default_rng(11).standard_normal(N))
NOT_OWN = 'continuation is not its own'
HEADER = 6


def frame(directive, **columns):
    df = DataFrame({'close': CLOSE, 'high': CLOSE + 1, 'low': CLOSE - 1, **columns})
    df[directive]
    return df


def tampered(df, words):
    """`df`'s pickled state with its first cached column's state words replaced."""
    state = dict(df.__reduce__()[1][0])
    computed = [dict(c) for c in state['computed']]
    at, _ = computed[0]['state']
    computed[0].update(state=(at, np.asarray(words, dtype=float)), state_before_last=None)
    return {**state, 'computed': computed}


def words_of(df):
    return np.array(dict(df.__reduce__()[1][0])['computed'][0]['state'][1])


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
    kernel = HEADER
    # the finite average's kernel: rows seen, then (period, cursor, inner, outer, delayed)
    assert words[kernel + 1] == 5.0
    forged = words.copy()
    forged[kernel] = 5.0           # five rows seen,
    forged[kernel + 2] = 4.0       # the period-5 stage stepped through four
    # its delayed slide: a sum no mean of its words gives, no missing row counted, at row 4
    forged[kernel + 3 + 8:kernel + 3 + 12] = [np.inf, 0.0, 0.0, 4.0]
    back = volas_rs._unpickle(tampered(df, forged))   # its words are counts: admitted
    back.append(one_more(df, p=5.0))
    got = back[TRIMA].to_numpy()
    want = recomputed(back, TRIMA, ['p'])
    np.testing.assert_array_equal(got, want)


# --- a recursive variable-period average's shared input tail ------------------------

EMA_MAVP = 'mavp:2,10,1@close,p'


def test_a_mavp_input_tail_shorter_than_its_widest_stage_reads_is_refused():
    df = frame(EMA_MAVP, p=np.full(N, 10.0))
    words = words_of(df)
    kernel = HEADER
    tail = int(words[kernel + 1])
    assert tail == 11 and words[kernel + 2 + tail] == 10.0   # the period-10 stage reads 11 inputs
    # two inputs fewer: the stage would read the rows seen and the tail length as inputs
    short = np.concatenate([words[:kernel + 2], words[kernel + 4:]])
    short[0] -= 2
    short[kernel + 1] = tail - 2
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
        volas_rs._unpickle(tampered(df, short))


def test_a_mavp_stage_whose_complete_count_is_no_count_is_refused():
    df = frame(EMA_MAVP, p=np.full(N, 10.0))
    words = words_of(df)
    count = HEADER + 2 + int(words[HEADER + 1]) + 1
    for word in [np.nan, -1.0, 2.5]:
        bad = words.copy()
        bad[count] = word
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
            volas_rs._unpickle(tampered(df, bad))


# --- the slots a line reads, and the complete rows a recursion carries --------------

@pytest.mark.parametrize('word', [np.nan, np.inf, -np.inf])
def test_a_recursive_tail_holding_a_row_that_is_not_complete_is_refused(word):
    df = frame('rsi:5')
    words = words_of(df)
    kernel, reach = int(words[0]), int(words[1])
    assert reach == 1 and words[3] == reach        # the close before the last row
    bad = words.copy()
    bad[HEADER + kernel] = word
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
        volas_rs._unpickle(tampered(df, bad))


def test_a_recursive_tails_warm_up_padding_is_its_own():
    # before its seed a recursion carries its complete rows padded on the left
    df = DataFrame({'close': CLOSE[:3]})
    df['rsi:5']
    words = words_of(df)
    assert int(words[0]) == 0 and words[3] < words[1] and np.isnan(words[HEADER])
    back = volas_rs._unpickle(tampered(df, words))
    back.append(DataFrame({'close': CLOSE[3:]}, index=list(range(3, N))))
    np.testing.assert_array_equal(back['rsi:5'].to_numpy(), DataFrame({'close': CLOSE})['rsi:5'].to_numpy())


def test_a_state_reading_fewer_slots_than_its_line_is_refused():
    df = frame('atr:5')
    words = words_of(df)
    kernel, reach, mask, stride = (int(words[i]) for i in (0, 1, 2, 4))
    assert mask == 0b111 and reach == 0 and stride == 1
    tails = HEADER + kernel
    # no slot at all: the header and the kernel alone
    none = words[:tails].copy()
    none[2] = 0
    # The seeded kernel holds the prior close. Drop the close operand's scratch slot.
    two = words[:-stride].copy()
    two[2] = 0b011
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
    ('stoch_momentum.signal:1,3,2', [-2]),
    ('tsi:3,3', [4]),
    ('trix:3', [3]),
    ('mass_index:25', [2]),
    ('kcw:3,2,1', [1, 4]),
    ('natr:2', [1]),
    ('ppo:3,4,1', [-4, -2]),
    ('ppo:2,3,6', [-4, -2]),
    ('ppo:1,5,7', [-(2 + 32 + 2 + 2), -2]),  # MAMA tail metadata, 32 prices, and two scale pairs
])
def test_a_recursive_ratio_refuses_malformed_checkpoint_scales(directive, scales):
    df = frame(directive)
    words = words_of(df)
    kernel_len = int(words[0])
    for scale in scales:
        pos = HEADER + (scale if scale >= 0 else kernel_len + scale)
        assert words[pos] == 0.0
        for invalid in [
            [np.nan, 0.0], [np.inf, 0.0], [-512., 0.0], [1.5, 0.0], [513., 0.0], [2.**32, 0.0],
            [2.**32 - 512., 2.**32 - 1.],  # Canonically encoded exponent -512.
            [4608.0, 2.**30],  # First 512-bit block above 2**62 + 4096.
        ]:
            bad = words.copy()
            bad[pos:pos + 2] = invalid
            with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
                volas_rs._unpickle(tampered(df, bad))


@pytest.mark.parametrize(('directive', 'scale_slot', 'tail_kind', 'expected'), [
    ('natr:2', 1, 'flat', 0.0),
    ('kcw:3,2,1', 1, 'flat', 0.0),
    ('ppo:3,4,1', -2, 'zero', float('inf')),
])
def test_a_maximum_scale_recursive_ratio_appends_exact_values(directive, scale_slot, tail_kind, expected):
    """A crafted checkpoint carrying the maximum decay scale appends exact values.

    Deterministic O(1) shift/conversion work bounds are enforced in Rust
    (`volas_numeric::ieee` and `volas_numeric::scale`).
    """
    df = frame(directive)
    words = words_of(df)
    kernel_len = int(words[0])
    pos = HEADER + (scale_slot if scale_slot >= 0 else kernel_len + scale_slot)
    np.testing.assert_array_equal(words[pos:pos + 2], [0.0, 0.0])
    words[pos:pos + 2] = [4096.0, 2.**30]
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
    pos = HEADER + 3
    np.testing.assert_array_equal(words[pos:pos + 2], [0.0, 0.0])
    words[pos:pos + 2] = [4096.0, 2.**30]
    back = volas_rs._unpickle(tampered(df, words))
    back.append(one_more(df))
    got = back['trix:3'].to_numpy()[-1]
    assert got == float('inf')


def test_adaptive_ppo_refuses_dual_or_pre_seed_decay_scale():
    kama_df = frame('ppo:2,3,6')
    kama_words = words_of(kama_df)
    kama_len = int(kama_words[0])
    # Fast stage is KAMA(2): [seen, kama, sum, comp, prior(4)] (8 words); slow KAMA(3) starts next.
    kama_slow_start = HEADER + 8
    kama_slow_decay = HEADER + kama_len - 2
    assert kama_words[kama_slow_start] == 4.0 and kama_words[kama_slow_decay] == 0.0
    kama_pre_seed = kama_words.copy()
    kama_pre_seed[kama_slow_start] = 1.0
    kama_pre_seed[kama_slow_decay] = 512.0
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
        volas_rs._unpickle(tampered(kama_df, kama_pre_seed))

    df = frame('ppo:1,5,7')
    words = words_of(df)
    kernel_len = int(words[0])
    # The MAMA scale precedes its prior-price buffer and the fast EMA's scale.
    slow_start = HEADER + 6
    scale_words = 2
    mama_prior_words = 2 + 32  # price buffer metadata and the MAMA lookback
    fast_scale = HEADER + kernel_len - scale_words
    mama_scale = fast_scale - mama_prior_words - scale_words
    assert words[slow_start] == 33.0 and words[mama_scale] == 0.0 and words[fast_scale] == 0.0

    # The MAMA leg's scale is part of its kernel, so a second scale is refused.
    dual = np.insert(words, fast_scale + 2, [512.0, 0.0])
    dual[0] += 2
    dual[mama_scale:mama_scale + 2] = [2.**32 - 64., 2.**32 - 1.]
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
        volas_rs._unpickle(tampered(df, dual))

    # Nonzero binary scale before MAMA has seeded.
    pre_seed = words.copy()
    pre_seed[slow_start] = 5.0
    pre_seed[mama_scale] = 512.0
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
        volas_rs._unpickle(tampered(df, pre_seed))
