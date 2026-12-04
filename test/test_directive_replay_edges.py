"""Cache refresh and boundary replay preserve directive values and types."""

import numpy as np
import pytest

from volas import DataFrame
from test.exact import assert_exact


def _state(df):
    return df.__reduce__()[1][0]


@pytest.mark.parametrize('directive', ['-(ema:3 > ema:5)', '-(-(ema:3 > ema:5))',
                                       '-(~(ema:3 > ema:5))', '-(close > ma:5)'])
@pytest.mark.parametrize('close', [21.0, np.nan])
def test_append_preserves_the_nullable_int64_result_of_a_chain(directive, close):
    values = np.arange(1.0, 21.0)
    frame = DataFrame({'close': values})
    assert frame[directive].dtype == 'int64'
    frame.append({'close': close})
    got = frame[directive]
    want = DataFrame({'close': np.r_[values, close]})[directive]
    assert got.dtype == want.dtype == 'int64'
    assert_exact(got.to_numpy(dtype='float64'), want.to_numpy(dtype='float64'))


@pytest.mark.parametrize('period', [1000, np.iinfo(np.uintp).max])
@pytest.mark.parametrize('fastk', [1, 5])
def test_stochrsi_mama_caches_state_without_retaining_inactive_period_rows(period, fastk):
    directive = f'stochrsi.d:14,{fastk},{period},7'
    values = 100.0 + np.sin(np.arange(701) * 0.37)
    frame = DataFrame({'close': values[:-1]})
    frame[directive]
    assert _state(frame)['computed'][0]['state'] is not None
    tail = frame.iloc[600:]
    state = _state(tail)
    # The closest anchor is row 511. Only the rows since it are kept.
    assert state['computed'][0]['checkpoint']['at'] == 511
    assert len(state['lead'][0][1][1]) == 88
    tail.append({'close': values[-1]})
    want = DataFrame({'close': values})[directive]
    assert_exact(tail[directive].to_numpy(), want.iloc[600:].to_numpy())


def test_nested_slice_replays_from_a_history_that_started_at_nonzero_origin():
    close = 100.0 + np.sin(np.arange(1150) * 0.31)
    values = {'close': close, 'high': close + 1.0, 'low': close - 1.0}
    directive = 'ema:5@(willr:5)'
    parent = DataFrame(values).iloc[511:]
    parent[directive]
    tail = parent.iloc[515:]
    state = _state(tail)
    assert state['computed'][0]['since'] == 511
    # The slice retains the nearby periodic anchor and the inputs its replay reads.
    assert state['computed'][0]['checkpoint']['at'] == 1023
    assert len(state['lead'][0][1][1]) == 6
    tail.iloc[0, 0] = 101.5
    replaced = {key: value[511:].copy() for key, value in values.items()}
    replaced['close'][515] = 101.5
    want = DataFrame(replaced)[directive].to_numpy()
    assert_exact(tail[directive].to_numpy(), want[515:])


@pytest.mark.parametrize('end', [521, 530, 551, 560])
def test_a_write_replays_raw_checkpoints_of_a_warming_mavp_chain(end):
    directive = 'ma:550@(mavp:2,10,1@close,p)'
    values = 10.0 + np.arange(end)
    periods = np.full(end, 3.0)
    frame = DataFrame({'close': values, 'p': periods})
    frame[directive]
    tail = frame.iloc[520:]
    checkpoint = _state(tail)['computed'][0]['checkpoint']
    assert checkpoint['at'] == 519
    assert checkpoint['state'] is None
    assert len(checkpoint['raw'][0][1][1]) == 520
    tail.iloc[0, 0] = 999.0
    values[520] = 999.0
    want = DataFrame({'close': values, 'p': periods})[directive]
    assert_exact(tail[directive].to_numpy(), want.iloc[520:].to_numpy())
    new_close = 10.0 + np.arange(end, end + 40)
    new_periods = np.full(40, 5.0)
    tail.append(DataFrame({'close': new_close, 'p': new_periods}, index=list(range(end, end + 40))))
    want = DataFrame({'close': np.r_[values, new_close], 'p': np.r_[periods, new_periods]})[directive]
    assert_exact(tail[directive].to_numpy(), want.iloc[520:].to_numpy())


def test_replay_of_a_newer_directive_excludes_another_directives_older_lead():
    close = 100.0 + np.sin(np.arange(1130) * 0.31)
    values = {'close': close, 'high': close + 1.0, 'low': close - 1.0}
    directive = 'ema:5@(willr:5)'
    source = DataFrame(values)
    source['ema:1000']
    parent = source.iloc[511:]
    parent[directive]
    prefix = parent.iloc[:17]
    assert len(_state(prefix)['lead'][0][1][1]) == 511
    prefix.append(DataFrame({k: v[528:529] for k, v in values.items()}, index=[528]))
    want = DataFrame({k: v[511:529] for k, v in values.items()})[directive]
    assert_exact(prefix[directive].to_numpy(), want.to_numpy())


def test_raw_warmup_checkpoint_accepts_lossless_widening_and_pickle():
    import pickle

    directive = 'ema:3+wma:600'
    source = DataFrame({'close': list(range(1, 581))})
    source[directive]
    sliced = source.iloc[550:]
    assert _state(sliced)['computed'][0]['checkpoint']['raw']
    sliced['close'] = [100.5] * 30
    sliced.fulfill()
    restored = pickle.loads(pickle.dumps(sliced))
    for _ in range(24):
        restored.append({'close': 101.5})
    expected = DataFrame({'close': [*map(float, range(1, 551)), *([100.5] * 30), *([101.5] * 24)]})
    assert_exact(restored[directive].to_numpy(), expected[directive].to_numpy()[550:])


def test_raw_warmup_checkpoint_refuses_a_nonnumeric_replacement():
    directive = 'ema:3+wma:600'
    source = DataFrame({'close': list(range(1, 581))})
    source[directive]
    sliced = source.iloc[550:]
    assert not _state(sliced)['lead']
    with pytest.raises(TypeError, match='checkpoint'):
        sliced['close'] = ['bad'] * 30
    assert sliced['close'].to_list() == list(range(551, 581))


def test_raw_warmup_checkpoint_with_stateless_operand_crosses_warmup_and_continues():
    directive = 'ema:3+wma:600+hhv:100@close'
    source = DataFrame({'close': list(range(1, 581))})
    source[directive]
    sliced = source.iloc[550:]
    assert _state(sliced)['computed'][0]['checkpoint']['raw']
    sliced['close'] = [100.5] * 30
    sliced.fulfill()
    for _ in range(24):
        sliced.append({'close': 101.5})
    expected = DataFrame({'close': [*map(float, range(1, 551)), *([100.5] * 30), *([101.5] * 24)]})
    assert_exact(sliced[directive].to_numpy(), expected[directive].to_numpy()[550:])
    sliced.append({'close': 102.5})
    expected_next = DataFrame({'close': [*map(float, range(1, 551)), *([100.5] * 30), *([101.5] * 24), 102.5]})
    assert_exact(sliced[directive].to_numpy(), expected_next[directive].to_numpy()[550:])


def test_raw_warmup_checkpoint_survives_anchor_slice_prefix_slice_and_compaction():
    # Advancing past an anchor boundary retains lead rows from the raw checkpoint.
    directive = 'ema:3+wma:600+hhv:600@close'
    seed = [float(i) for i in range(1, 581)]
    tail_vals = [101.5] * 600
    source = DataFrame({'close': seed})
    source[directive]
    sliced = source.iloc[550:]
    sliced.append(DataFrame({'close': tail_vals}, index=list(range(580, 1180))))
    sliced.fulfill()
    far = sliced.iloc[520:]
    far.iloc[0, 0] = 999.0
    full_far = [*seed, *tail_vals]
    full_far[1070] = 999.0
    assert_exact(far[directive].to_numpy(), DataFrame({'close': full_far})[directive].to_numpy()[1070:])

    # A prefix slice recovers its carried states lazily from the raw warm-up checkpoint.
    prefix = sliced.iloc[:60]
    prefix.append(DataFrame({'close': [102.5]}, index=[610]))
    full_prefix = [*seed, *tail_vals[:30], 102.5]
    assert_exact(prefix[directive].to_numpy(), DataFrame({'close': full_prefix})[directive].to_numpy()[550:])

    # Wrapping a raw-checkpoint slice in a windowed frame captures pending across replay and compacts cleanly.
    window_dir = 'ema:3+wma:600'
    src_w = DataFrame({'close': seed})
    src_w[window_dir]
    win = DataFrame(src_w.iloc[550:], window=10, max_lookback=[window_dir])
    pre_compact = [101.5] * 1185
    post_compact = [102.5] * 15
    win.append(DataFrame({'close': pre_compact}, index=list(range(580, 1765))))
    win.fulfill()
    win.append(DataFrame({'close': post_compact}, index=list(range(1765, 1780))))
    win.fulfill()
    win.iloc[0, 0] = 999.0
    full_win = [*seed, *pre_compact, *post_compact]
    full_win[-10] = 999.0
    assert_exact(win[window_dir].to_numpy(), DataFrame({'close': full_win})[window_dir].to_numpy()[-10:])


@pytest.mark.parametrize('matype', [1, 3, 4, 6, 7, 8])
@pytest.mark.parametrize('template', [
    'ma:550@(mavp:2,3,{mt}@(1),(2))',
    'mavp:2,3,{mt}@(ma:550@(1)),(2)',
])
@pytest.mark.parametrize('offset', [0, 100])
def test_zero_column_mavp_chains_continue_across_slice_append_write_window_and_pickle(
    matype, template, offset,
):
    import pickle

    cmd = template.format(mt=matype)
    total = offset + 590
    seed_end = offset + 521
    base = DataFrame({'unused': np.arange(float(total))})
    full = base.iloc[offset:]
    want = full[cmd].to_numpy()[520:]
    assert np.isfinite(want[-1])

    seed = base.iloc[offset:seed_end]
    seed[cmd]
    tail = seed.iloc[520:]
    cp = _state(tail)['computed'][0]['checkpoint']
    assert cp['at'] == offset + 519
    assert cp['state'] is None
    assert cp['raw_rows'] == 520
    assert cp['raw'] == []

    extra = DataFrame(
        {'unused': np.arange(float(seed_end), float(total))},
        index=list(range(seed_end, total)),
    )

    # 1. Direct slice + append.
    direct = tail.copy()
    direct.append(extra)
    assert_exact(direct[cmd].to_numpy(), want)

    # 2. Pickle round-trip + append.
    restored = pickle.loads(pickle.dumps(tail))
    restored.append(extra)
    assert_exact(restored[cmd].to_numpy(), want)

    # 3. Mutating an unrelated column on the slice, reading, then appending still replays cleanly.
    mutated = tail.copy()
    mutated.iloc[0, 0] = -1.0
    assert_exact(mutated[cmd].to_numpy(), want[:1])
    mutated.append(extra)
    assert_exact(mutated[cmd].to_numpy(), want)

    # 4. Wrapping the slice in a windowed frame and appending across compaction.
    if matype == 1 and offset == 0:
        win = DataFrame(tail, window=10, max_lookback=[cmd])
        win.append(extra)
        assert_exact(win[cmd].to_numpy(), want[-10:])

