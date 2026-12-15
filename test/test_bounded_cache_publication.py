"""Bounded declaration and cached presentation behavior at Python entry points."""
import numpy as np
import pytest

from volas import DataFrame


def test_empty_declaration_preserves_the_window_error_order():
    with pytest.raises(ValueError, match='window must be a positive integer'):
        DataFrame({'close': [2.0]}, window=0, max_lookback=[])
    with pytest.raises(ValueError, match='window must be a positive integer'):
        DataFrame({'close': [2.0]}, window=0, max_lookback=-1)
    with pytest.raises(ValueError, match=r'max_lookback=\[\] declares no directive'):
        DataFrame({'close': [2.0]}, window=2, max_lookback=[])


@pytest.mark.parametrize('list_read', [False, True])
def test_cache_presentation_keeps_the_returned_values_after_refresh(list_read):
    live = DataFrame({'close': [2.0, 4.0, 8.0, 16.0]}, window=2, max_lookback=3)
    name = 'midpoint:2'

    def read():
        return live[[name]][name] if list_read else live[name]

    old = read()
    np.testing.assert_array_equal(old.to_numpy(), [6.0, 12.0])
    live.append(DataFrame({'close': [32.0]}))
    np.testing.assert_array_equal(read().to_numpy(), [12.0, 24.0])
    np.testing.assert_array_equal(old.to_numpy(), [6.0, 12.0])


def test_bounded_exec_admits_visible_integer_inputs_and_reports_the_absolute_row():
    large = 2**53 + 1
    values = list(range(1, 16))
    values[13] = large
    live = DataFrame({'close': values}, window=2, max_lookback=4)
    with pytest.raises(ValueError, match=r'row 13\b'):
        live.exec('midpoint:2')
    live['close'] = [14, 15]
    np.testing.assert_array_equal(live.exec('midpoint:2'), [13.5, 14.5])


@pytest.mark.parametrize(('name', 'reason'), [
    ('ma:4', r'running accumulator \(a class-2 directive\)'),
    ('increase:3', r'counts a run of rows \(a class-3 directive\)'),
    ('ema:5', r'depends on every row before it, and the frame keeps only its last 9 rows'),
])
def test_bounded_rejection_formats_the_common_reason_with_python_context(name, reason):
    frame = DataFrame({'close': list(range(12))}, window=4, max_lookback=5)
    with pytest.raises(ValueError, match=reason + r'\. Declare it when constructing the frame'):
        frame.exec(name)
