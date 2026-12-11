"""A window remembers its first value after the signal and its inputs leave."""

from copy import deepcopy
import pickle

import numpy as np
import pytest

import volas
from volas import NA, DataFrame, directive_lookback


PIVOT = 'pivothigh:1,1'
PIVOT_VALUES = [1., 3., 1., 2., 3., 4., 5., 6., 7.]


def test_pivot_read_order_does_not_change_ready():
    lazy = DataFrame({'high': [1.]}, window=2, max_lookback=[PIVOT])
    eager = lazy.copy()
    for value in PIVOT_VALUES[1:5]:
        lazy.append({'high': value})
        eager.append({'high': value})
        eager[PIVOT]

    assert eager.ready
    assert lazy.ready == eager.ready


def test_pivot_window_stays_ready_after_the_only_confirmation():
    frame = DataFrame({'high': [1.]}, window=2, max_lookback=[PIVOT])
    observed = [frame.ready]
    for value in PIVOT_VALUES[1:5]:
        frame.append({'high': value})
        observed.append(frame.ready)

    assert observed == [False, False, False, True, True]


@pytest.fixture(params=[
    pytest.param((PIVOT, {'high': PIVOT_VALUES}, 2, 3.), id='pivot-high'),
    pytest.param(('pivotlow:1,1', {'low': [3., 1., 3., 2., 1., 0., -1., -2., -3.]},
                  2, 1.), id='pivot-low'),
    pytest.param(('pivothigh:1,1@(roc:1)', {'close': [2., 4., 12., 12., 12., 12., 12., 12., 12.]},
                  3, 200.), id='swing-in-rate-of-change'),
    pytest.param(('close >< open', {'close': [1., 3.] + [None] * 7, 'open': [2.] * 9},
                  1, True), id='cross'),
    pytest.param(('roc:2', {'close': [1., 2., 3.] + [None] * 6}, 2, 200.), id='roc'),
    pytest.param(('hhv:2', {'high': [1., 2.] + [None] * 7}, 1, 2.), id='hhv'),
    pytest.param(('ma:2', {'close': [1., 2.] + [None] * 7}, 1, 1.5), id='running-mean'),
    pytest.param(('ema:2', {'close': [1., 2.] + [None] * 7}, 1, 1.5), id='recursive-mean'),
    pytest.param(('increase:2', {'close': [1., 2., 3.] + [None] * 6}, 2, True), id='run-count'),
])
def sparse_series(request):
    directive, data, first, signal = request.param
    values = DataFrame(data)[directive]
    assert values.iloc[first] == signal
    assert values.notna().to_list() == [row == first for row in range(9)]
    return directive, data, first


def _first_present(frame):
    return frame.__reduce__()[1][0]['computed'][0]['first_present']


def _pickle_roundtrip(frame):
    return pickle.loads(pickle.dumps(frame))


@pytest.mark.parametrize('window', [1, 2, 4])
@pytest.mark.parametrize('time_frame', [None, '5m'])
@pytest.mark.parametrize('duplicate', [None, DataFrame.copy, DataFrame, deepcopy, _pickle_roundtrip],
                         ids=['original', 'copy', 'constructor-copy', 'deepcopy', 'pickle'])
def test_first_output_survives_missing_or_signal_free_appends(sparse_series, window, time_frame, duplicate):
    directive, data, first = sparse_series
    # Repeat the final quiet bar until even the widest window compacts.
    data = {name: values + [values[-1]] * 6 for name, values in data.items()}
    index = np.datetime64('2024-01-01') + np.arange(15) * np.timedelta64(5, 'm')

    def rows(start, stop):
        kwargs = {'index': index[start:stop]} if time_frame else {}
        return DataFrame({name: values[start:stop] for name, values in data.items()}, **kwargs)

    lazy = DataFrame(rows(0, 1), time_frame=time_frame, window=window, max_lookback=[directive])
    eager = lazy.copy()
    expected = []
    observed = []
    for end in range(1, 16):
        if end > 1:
            bar = rows(end - 1, end)
            lazy.append(bar)
            eager.append(bar)
            eager[directive]
        if end == first + 1 and duplicate is not None:
            lazy = duplicate(lazy)
        expected.append(end - window >= first)
        observed.append(lazy.ready)
    assert observed == expected
    assert eager.ready
    assert lazy.__reduce__()[1][0]['origin'] > first
    assert _first_present(lazy) == _first_present(eager) == first


@pytest.mark.parametrize('kind', ['seed', 'batch', 'contiguous', 'projection'])
def test_sparse_warmup_position_matches_complete_seed(sparse_series, kind):
    directive, data, first = sparse_series
    full = DataFrame(data)
    if kind == 'seed':
        frame = DataFrame(data, window=2, max_lookback=[directive])
    elif kind == 'batch':
        frame = DataFrame(full.iloc[:1], window=2, max_lookback=[directive])
        frame.append(full.iloc[1:])
    elif kind == 'contiguous':
        source = DataFrame(full.iloc[:1], window=2, max_lookback=[directive])
        source.append(full.iloc[1:])
        source.fulfill()
        frame = DataFrame(source.tail(2), window=2, max_lookback=[directive])
    else:
        source = DataFrame(full.iloc[:1], window=2, max_lookback=[directive])
        source.append(full.iloc[1:])
        source[[*data, directive]]
        frame = DataFrame(source, window=2, max_lookback=[directive])
    assert frame.ready
    assert _first_present(frame) == first


def test_new_finite_cache_records_available_history_before_rewindowing():
    frame = DataFrame({'high': PIVOT_VALUES[:4]}, window=2, max_lookback=directive_lookback(PIVOT))
    frame.append({'high': PIVOT_VALUES[4]})
    assert frame[PIVOT].isna().to_list() == [True, True]

    rewindowed = DataFrame(frame, window=2, max_lookback=[PIVOT])
    assert rewindowed.ready
    assert _first_present(rewindowed) == 2


def test_undeclared_cache_keeps_first_output_until_it_becomes_declared():
    frame = DataFrame({'high': [1.]}, window=2, max_lookback=directive_lookback(PIVOT))
    frame[PIVOT]
    for value in PIVOT_VALUES[1:]:
        frame.append({'high': value})
    frame.fulfill()

    rewindowed = DataFrame(frame, window=2, max_lookback=[PIVOT])
    assert rewindowed.ready
    assert _first_present(rewindowed) == 2


@pytest.mark.parametrize('declared', [False, True])
def test_new_finite_cache_can_ignore_an_expired_input_error(declared):
    # The invalid int64 lies before the two visible rows and their two operands.
    directive = 'roc:2'
    frame = DataFrame({'close': [2**53 + 1, 1, 2, 3, 4]}, window=2,
                      max_lookback=[directive] if declared else 2)
    assert frame[directive].to_list() == [200., 100.]
    assert _first_present(frame) == 3


def test_new_finite_cache_rejects_an_inexact_input_it_still_needs():
    frame = DataFrame({'close': [2**53 + 1, 1, 2, 3]}, window=2, max_lookback=2)
    with pytest.raises(volas.errors.PrecisionLossError, match=r'9007199254740993.*2\^53'):
        frame['roc:2']
    assert frame.columns == ['close']


def test_first_output_can_read_operands_from_a_contiguous_derived_frame():
    source = DataFrame({'high': [1., 3.]})
    source[PIVOT]
    frame = DataFrame(source.tail(1), window=1, max_lookback=[PIVOT])
    assert not frame.ready

    frame.append({'high': 1.})
    assert frame.ready
    assert _first_present(frame) == 2
    assert frame[PIVOT].to_list() == [3.]


@pytest.mark.parametrize('long_operand', ['roc:5', 'ema:5'])
@pytest.mark.parametrize(('operator', 'row', 'value'), [('|', 1., True), ('&', -1., False)])
def test_logical_short_circuit_can_warm_before_the_lookback(long_operand, operator, row, value):
    directive = f'(close > 0) {operator} (close > {long_operand})'
    lazy = DataFrame({'close': [NA]}, window=1, max_lookback=[directive])
    eager = lazy.copy()
    lazy.append({'close': row})
    eager.append({'close': row})

    assert eager[directive].to_list() == [value]
    assert eager.ready
    assert lazy.ready
    assert _first_present(lazy) == 1


def test_replacing_the_forming_row_retracts_its_first_output():
    frame = DataFrame({'high': [1., 3., 1.]}, index=[0, 1, 2], window=1, max_lookback=[PIVOT])
    assert frame.ready

    frame.append(DataFrame({'high': [4.]}, index=[2]))
    assert not frame.ready
    assert _first_present(frame) is None

    frame.append(DataFrame({'high': [1.]}, index=[3]))
    assert frame.ready
    assert _first_present(frame) == 3


# Assignment: a write to an input column changes which output comes first, and the
# frame records that at the write, whether or not the column is read.

_CLOSE = 0


def _write_last_close(frame, form, value):
    label = frame.index[-1]
    if form == 'column':
        frame['close'] = [value]
    elif form == 'iloc':
        frame.iloc[-1, _CLOSE] = value
    elif form == 'loc':
        frame.loc[label, 'close'] = value
    elif form == 'iat':
        frame.iat[-1, _CLOSE] = value
    else:
        frame.at[label, 'close'] = value


def _assignment_frame(directive, close, time_frame):
    # One visible row; the hidden margin holds the earlier closes.
    kwargs = {}
    if time_frame:
        kwargs = {'index': np.datetime64('2024-01-01') + np.arange(len(close)) * np.timedelta64(5, 'm'),
                  'time_frame': time_frame}
    return DataFrame({'close': close}, window=1, max_lookback=[directive], **kwargs)


WRITES = ['column', 'iloc', 'loc', 'iat', 'at']


@pytest.mark.parametrize('form', WRITES)
@pytest.mark.parametrize('time_frame', [None, '5m'])
@pytest.mark.parametrize(('directive', 'value'), [
    # close 1 then the written 2 on the visible row
    ('ma:2', 1.5), ('ema:2', 1.5), ('hhv:2@close', 2.), ('roc:1', 100.),
])
def test_an_assigned_first_output_makes_the_window_ready(form, time_frame, directive, value):
    lazy = _assignment_frame(directive, [1., NA], time_frame)
    assert not lazy.ready
    eager = lazy.copy()
    _write_last_close(lazy, form, 2.)
    _write_last_close(eager, form, 2.)
    assert eager[directive].to_list() == [value]
    assert lazy.ready and eager.ready
    assert _first_present(lazy) == _first_present(eager) == 1


@pytest.mark.parametrize('form', WRITES)
@pytest.mark.parametrize('time_frame', [None, '5m'])
def test_an_assignment_retracts_the_first_output_it_rewrote(form, time_frame):
    # ma:2 first reads two closes on the visible row: missing it again leaves no value.
    lazy = _assignment_frame('ma:2', [NA, 1., 2.], time_frame)
    assert lazy.ready
    assert _first_present(lazy) == 2
    eager = lazy.copy()
    _write_last_close(lazy, form, NA)
    _write_last_close(eager, form, NA)
    assert eager['ma:2'].isna().to_list() == [True]
    assert not lazy.ready and not eager.ready
    assert _first_present(lazy) is _first_present(eager) is None


# A failing row later in a batch: the outputs before it are still recorded.

@pytest.mark.parametrize(('directive', 'column', 'head', 'first'), [
    ('pivothigh:1,1', 'high', [1, 3, 1], 2),
    ('pivotlow:1,1', 'low', [3, 1, 3], 2),
    ('roc:1', 'close', [1, 2, 3], 1),
    ('hhv:2', 'high', [1, 2, 3], 1),
    ('ma:2', 'close', [1, 2, 3], 1),
    ('sum:2', 'close', [1, 2, 3], 1),
    ('wma:2', 'close', [1, 2, 3], 1),
    ('stddev:2', 'close', [1, 2, 3], 1),
])
def test_a_later_inexact_input_keeps_the_batch_prefix(directive, column, head, first):
    # 2^53 + 1 cannot enter float64 math; every output before it reads only exact rows.
    bad = 2**53 + 1
    batch = DataFrame({column: head[:1]}, window=2, max_lookback=[directive])
    rows = batch.copy()
    batch.append(DataFrame({column: [*head[1:], bad]}))
    for value in [*head[1:], bad]:
        rows.append({column: value})
    assert _first_present(batch) == _first_present(rows) == first
    with pytest.raises(volas.errors.PrecisionLossError, match='9007199254740993'):
        batch.fulfill()
    # Later rows push the inexact input out of the retained rows.
    for value in range(4, 20):
        batch.append({column: value})
        rows.append({column: value})
    for frame in (batch, rows):
        frame.fulfill()
        assert frame.ready
        assert _first_present(frame) == first
    assert batch[directive].isna().to_list() == rows[directive].isna().to_list()
    np.testing.assert_array_equal(batch[directive].to_numpy(dtype='float64'), rows[directive].to_numpy(dtype='float64'))


def test_a_cold_recursive_cache_continues_from_its_last_append():
    # ema:3 over missing closes never seeds; each append continues its unseeded state.
    frame = DataFrame({'close': [NA]}, window=4, max_lookback=['ema:3'])
    for _ in range(40):
        frame.append({'close': NA})
        state = frame.__reduce__()[1][0]
        column = state['computed'][0]
        assert column['valid_rows'] == frame._physical_height
        assert column['state']['binding']['covered'][1] == state['origin'] + frame._physical_height
        assert column['first_present'] is None
    assert not frame.ready
    frame.append({'close': 3.})
    frame.append({'close': 5.})
    frame.append({'close': 7.})
    assert _first_present(frame) == 43
    assert frame['ema:3'].to_list()[-1] == 5.


def test_a_hidden_inexact_input_restarts_a_cold_window_at_the_retained_rows():
    # roc:1 reads two closes. The batch puts 2^53 + 1 right after the one-row seed: no
    # output precedes it, and the margin no longer holds it, so the window restarts at
    # its retained rows and records the first output there.
    frame = DataFrame({'close': [1]}, window=2, max_lookback=['roc:1'])
    frame.append(DataFrame({'close': [2**53 + 1, *range(1, 11)]}))
    twin = DataFrame({'close': [1, 1, *range(1, 11)]})['roc:1'].to_list()
    assert frame.ready
    first = _first_present(frame)
    assert first is not None and first > 1
    assert frame['roc:1'].to_list() == twin[-2:]
