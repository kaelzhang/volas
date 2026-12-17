"""In-place writes preserve the identity of surviving cached directives."""

import pickle

import numpy as np
import pytest

from volas import DataFrame


TARGET = 'llv:2'
DEPENDENT = 'hhv:2@(llv:2)'
PATHS = ['iloc', 'iat', 'loc', 'at', 'row-mask', 'bool-frame', 'column']


def _write(frame, path, name=TARGET):
    first_label = frame.index[0]
    position = frame.columns.index(name)
    first_row = [True] + [False] * (len(frame) - 1)
    if path == 'iloc':
        frame.iloc[0, position] = 99.
    elif path == 'iat':
        frame.iat[0, position] = 99.
    elif path == 'loc':
        frame.loc[first_label, name] = 99.
    elif path == 'at':
        frame.at[first_label, name] = 99.
    elif path == 'row-mask':
        frame[first_row] = 99.
    elif path == 'bool-frame':
        mask = {col: first_row if col == name else [False] * len(frame) for col in frame.columns}
        frame[DataFrame(mask, index=frame.index)] = 99.
    else:
        frame[name] = 99.


def _check_round_trip(frame, expected, computed, ready):
    # Pickle both before and after fulfill: stale cursors and finalized states
    # must both restore the same identities and values.
    unfulfilled = pickle.loads(pickle.dumps(frame))
    frame.fulfill()
    fulfilled = pickle.loads(pickle.dumps(frame))
    for restored in (frame, unfulfilled, fulfilled):
        assert restored.ready is ready
        assert {col for col in restored.columns if restored.is_computed(col)} == computed
        for name, values in expected.items():
            np.testing.assert_array_equal(restored.get_column(name).to_numpy(), values)
            np.testing.assert_array_equal(restored.exec(name), values)


@pytest.mark.parametrize('path', PATHS)
@pytest.mark.parametrize('scope', ['unbounded', 'cached-window', 'declared-window'])
@pytest.mark.parametrize('dependent', [False, True], ids=['alone', 'dependent'])
@pytest.mark.parametrize('stale', [False, True], ids=['fresh', 'stale'])
def test_in_place_write_keeps_cached_values_and_window_declarations(path, scope, dependent, stale):
    directives = [TARGET, DEPENDENT] if dependent else [TARGET]
    options = {
        'unbounded': {},
        'cached-window': {'window': 3, 'max_lookback': 2},
        'declared-window': {'window': 3, 'max_lookback': directives},
    }[scope]
    frame = DataFrame({'low': [1., 2., 3., 4., 5.]}, **options)
    for name in directives:
        frame[name]
    if stale:
        frame.append({'low': 6.})
    assert frame.ready
    expected = {name: frame.exec(name) for name in frame.columns}
    computed = set(directives)

    if stale and (path != 'column' or scope != 'unbounded'):
        with pytest.raises(ValueError, match=r'call fulfill\(\)'):
            _write(frame, path)
    elif dependent and path != 'row-mask':
        with pytest.raises(ValueError, match=r'cannot add column "llv:2": it shadows the built-in command "llv:2"'):
            _write(frame, path)
    else:
        _write(frame, path)
        if path == 'row-mask':
            for values in expected.values():
                values[0] = 99.
            computed.clear()
        else:
            computed.remove(TARGET)
            if path == 'column':
                expected[TARGET][:] = 99.
            else:
                expected[TARGET][0] = 99.

    _check_round_trip(frame, expected, computed, True)


def test_overwriting_a_stale_window_cannot_freeze_hidden_placeholders():
    frame = DataFrame({'close': [1., 2., 3., 4., 5.]}, window=3, max_lookback=['ma:3'])
    for value in (6., 7., 8., 9.):
        frame.append({'close': value})

    with pytest.raises(ValueError, match=r'call fulfill\(\)'):
        frame['ma:3'] = [100., 200., 300.]
    frame.fulfill()
    frame['ma:3'] = [100., 200., 300.]
    np.testing.assert_array_equal(frame.exec('llv:2@(ma:3)'), [5., 100., 200.])
    _check_round_trip(frame, {'ma:3': [100., 200., 300.]}, set(), True)


@pytest.mark.parametrize('path', ['iloc', 'row-mask', 'bool-frame'])
def test_empty_selections_keep_all_declared_directives(path):
    frame = DataFrame({'low': [1., 2., 3., 4., 5.]}, window=3, max_lookback=[TARGET, DEPENDENT])
    expected = {name: frame.exec(name) for name in frame.columns}
    empty = [False] * len(frame)
    if path == 'iloc':
        frame.iloc[:0, frame.columns.index(TARGET)] = 99.
    elif path == 'row-mask':
        frame[empty] = 99.
    else:
        frame[DataFrame(dict.fromkeys(frame.columns, empty), index=frame.index)] = 99.
    _check_round_trip(frame, expected, {TARGET, DEPENDENT}, True)


def test_bool_frame_can_override_a_cached_command_and_its_user_together():
    frame = DataFrame({'low': [1., 2., 3., 4., 5.]}, window=3, max_lookback=[TARGET, DEPENDENT])
    mask = DataFrame({'low': [False] * 3, TARGET: [True, False, False], DEPENDENT: [False, True, False]},
                     index=frame.index)
    frame[mask] = 99.
    _check_round_trip(frame, {'low': [3., 4., 5.], TARGET: [99., 3., 4.],
                              DEPENDENT: [2., 99., 4.]}, set(), True)


def test_a_surviving_declaration_still_controls_readiness():
    other = 'hhv:6@low'
    frame = DataFrame({'low': [1., 2., 3., 4., 5.]}, window=2, max_lookback=[TARGET, other])
    frame[TARGET] = 99.
    assert not frame.ready
    _check_round_trip(frame, {TARGET: [99., 99.], other: [np.nan, np.nan]}, {other}, False)
    frame.append({'low': 6., TARGET: 90.})
    frame.append({'low': 7., TARGET: 91.})
    frame.fulfill()
    _check_round_trip(frame, {TARGET: [90., 91.], other: [6., 7.]}, {other}, True)


def test_a_cell_override_cannot_silently_rebind_a_recursive_cached_user():
    base, dependent = 'ma:2', 'ema:2@(ma:2)'
    frame = DataFrame({'close': [1., 2., 3., 4.]})
    frame[base]
    frame[dependent]
    expected = {name: frame.exec(name) for name in frame.columns}
    with pytest.raises(ValueError, match=r'cannot add column "ma:2": it shadows the built-in command "ma:2"'):
        frame.iat[0, 1] = 99.
    _check_round_trip(frame, expected, {base, dependent}, True)
