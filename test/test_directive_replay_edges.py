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
