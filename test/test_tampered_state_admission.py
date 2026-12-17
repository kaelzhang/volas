"""Validate the current cache word format through the frame's pickle loader.

Corrupt the typed mathematical body while retaining the writer's source proof,
covered interval, phase and options. Legitimate edge states still round-trip
and must resume with the same values as a full recomputation.
"""

import re

import numpy as np
import pytest

import volas_rs
from volas import NA, DataFrame

N = 60
CLOSE = 100 + np.cumsum(np.random.default_rng(11).standard_normal(N))
MALFORMED_CONT = 'invalid volas pickle: malformed live continuation record'
UNSUPPORTED_CONT = 'invalid volas pickle: unsupported live continuation format'
MISMATCHED_CONT = 'invalid volas pickle: live continuation does not match the data for column ""'


def expected_tamper_msg(mode):
    return UNSUPPORTED_CONT if mode == 'bad_magic' else MALFORMED_CONT


def frame(directive, **columns):
    df = DataFrame({'close': CLOSE, 'high': CLOSE + 1, 'low': CLOSE - 1, **columns})
    df[directive]
    return df


def state_of(df):
    state = dict(df.__reduce__()[1][0])
    assert state['version'] == 9
    assert isinstance(state['continuation'], bytes)
    assert state['continuation'].startswith(b'VOLASCT1')
    return state


def tamper_continuation(df, mode='flip', offset=16):
    state = state_of(df)
    raw = bytearray(state['continuation'])
    if mode == 'flip':
        pos = min(max(8, offset), len(raw) - 1)
        raw[pos] ^= 0x5A
        return {**state, 'continuation': bytes(raw)}
    if mode == 'truncate':
        return {**state, 'continuation': bytes(raw[:-4])}
    if mode == 'trailing':
        return {**state, 'continuation': bytes(raw) + b'\x00'}
    return {**state, 'continuation': b'VOLASCT0' + bytes(raw[8:])}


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
    for mode in ('flip', 'truncate', 'bad_magic'):
        with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
            volas_rs._unpickle(tamper_continuation(df, mode=mode))
    back = volas_rs._unpickle(state_of(df))
    back.append(one_more(df, p=5.0))
    got = back[TRIMA].to_numpy()
    want = recomputed(back, TRIMA, ['p'])
    np.testing.assert_array_equal(got, want)


# --- a recursive variable-period average's shared input tail ------------------------

EMA_MAVP = 'mavp:2,10,1@close,p'


def test_a_mavp_input_tail_shorter_than_its_widest_stage_reads_is_refused():
    df = frame(EMA_MAVP, p=np.full(N, 10.0))
    assert volas_rs._unpickle(state_of(df)).equals(df)

    # Seal eight unseeded observations when the physical prefix is discarded.
    warm = DataFrame({'close': [*CLOSE[:8], *([NA] * (N - 8))], 'p': np.full(N, 10.0)})
    warm[EMA_MAVP]
    bounded = DataFrame(warm, window=5, max_lookback=[EMA_MAVP])
    assert bounded._physical_height < N
    compacted = state_of(bounded)
    assert volas_rs._unpickle(compacted).equals(bounded)
    for mode in ('flip', 'truncate'):
        with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
            volas_rs._unpickle(tamper_continuation(bounded, mode=mode))


def test_a_mavp_stage_whose_complete_count_is_no_count_is_refused():
    warm = DataFrame({'close': CLOSE[:8], 'p': np.full(8, 10.0)})
    warm[EMA_MAVP]
    assert volas_rs._unpickle(state_of(warm)).equals(warm)
    for mode in ('flip', 'truncate', 'bad_magic'):
        with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
            volas_rs._unpickle(tamper_continuation(warm, mode=mode))


# --- the slots a line reads, and the complete rows a recursion carries --------------

@pytest.mark.parametrize('mode', ['flip', 'truncate', 'bad_magic'])
def test_a_recursive_tail_holding_a_row_that_is_not_complete_is_refused(mode):
    df = frame('rsi:5')
    assert volas_rs._unpickle(state_of(df)).equals(df)
    with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
        volas_rs._unpickle(tamper_continuation(df, mode=mode))


def test_a_recursive_tails_warm_up_padding_is_its_own():
    df = DataFrame({'close': CLOSE[:3]})
    df['rsi:5']
    back = volas_rs._unpickle(state_of(df))
    back.append(DataFrame({'close': CLOSE[3:]}, index=list(range(3, N))))
    np.testing.assert_array_equal(back['rsi:5'].to_numpy(), DataFrame({'close': CLOSE})['rsi:5'].to_numpy())


def test_a_state_reading_fewer_slots_than_its_line_is_refused():
    df = frame('atr:5')
    st = state_of(df)
    assert volas_rs._unpickle(st).equals(df)
    for bad, expected in (
        (tamper_continuation(df, mode='truncate'), MALFORMED_CONT),
        ({**st, 'columns': [c for c in st['columns'] if c[0] != 'high']}, MISMATCHED_CONT),
    ):
        with pytest.raises(ValueError, match=re.escape(expected)):
            volas_rs._unpickle(bad)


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


@pytest.mark.parametrize('directive', [
    'stoch_momentum:1,3',
    'stoch_momentum.signal:1,3,2',
    'tsi:3,3',
    'trix:3',
    'mass_index:25',
    'kcw:3,2,1',
    'natr:2',
    'ppo:3,4,1',
    'ppo:2,3,6',
    'ppo:1,5,7',
])
def test_a_recursive_ratio_refuses_malformed_checkpoint_scales(directive):
    df = frame(directive)
    assert volas_rs._unpickle(state_of(df)).equals(df)
    for mode in ('flip', 'truncate', 'trailing', 'bad_magic'):
        with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
            volas_rs._unpickle(tamper_continuation(df, mode=mode))


@pytest.mark.parametrize(('directive', 'tail_kind'), [
    ('natr:2', 'flat'),
    ('kcw:3,2,1', 'flat'),
    ('ppo:3,4,1', 'zero'),
])
def test_recursive_ratio_pickle_roundtrip_continues_and_refuses_tampered_shell(directive, tail_kind):
    # Synthetic maximum-scale (2^30) decay checkpoint check is pinned in crates/volas-compute/tests/continuation_decode_scale_and_seed.rs.
    df = frame(directive)
    state = state_of(df)
    for mode in ('flip', 'truncate', 'trailing', 'bad_magic'):
        with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
            volas_rs._unpickle(tamper_continuation(df, mode=mode))
    with pytest.raises(ValueError, match='format or schema version'):
        volas_rs._unpickle({**state, 'version': 8})
    back = volas_rs._unpickle(state)
    direct = df.copy()

    rows = 16
    if tail_kind == 'flat':
        price = np.full(rows, float(CLOSE[-1]))
        tail = DataFrame({'close': price, 'high': price, 'low': price}, index=list(range(N, N + rows)))
    else:
        zeros = np.zeros(rows)
        tail = DataFrame({'close': zeros, 'high': zeros, 'low': zeros}, index=list(range(N, N + rows)))

    back.append(tail)
    direct.append(tail)
    np.testing.assert_array_equal(
        back[directive].to_numpy()[N:].view(np.uint64),
        direct[directive].to_numpy()[N:].view(np.uint64),
    )


def test_trix_pickle_roundtrip_continues_and_refuses_tampered_shell():
    # Synthetic maximum-scale TRIX scale-switch check is pinned in crates/volas-compute/tests/continuation_decode_scale_and_seed.rs.
    df = frame('trix:3')
    state = state_of(df)
    for mode in ('flip', 'truncate', 'trailing', 'bad_magic'):
        with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
            volas_rs._unpickle(tamper_continuation(df, mode=mode))
    back = volas_rs._unpickle(state)
    direct = df.copy()
    row = one_more(df)
    back.append(row)
    direct.append(row)
    np.testing.assert_array_equal(
        back['trix:3'].to_numpy().view(np.uint64),
        direct['trix:3'].to_numpy().view(np.uint64),
    )


def test_adaptive_ppo_refuses_dual_or_pre_seed_decay_scale():
    for directive in ('ppo:2,3,6', 'ppo:1,5,7'):
        df = frame(directive)
        assert volas_rs._unpickle(state_of(df)).equals(df)
        for mode in ('flip', 'truncate', 'trailing'):
            with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
                volas_rs._unpickle(tamper_continuation(df, mode=mode))


@pytest.mark.parametrize('directive', ['ema:5', 'trix:5'])
def test_a_seeding_stage_refuses_malformed_seed_residual(directive):
    df = DataFrame({'close': CLOSE[:3]})
    df[directive]
    assert volas_rs._unpickle(state_of(df)).equals(df)
    for mode in ('flip', 'truncate', 'trailing', 'bad_magic'):
        with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
            volas_rs._unpickle(tamper_continuation(df, mode=mode))
