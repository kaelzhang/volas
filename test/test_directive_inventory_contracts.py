import numpy as np
import pytest

import volas
import volas_rs
from test.exact import assert_exact
from test.harness.inventory import _fixture, executable_lines
from test.test_missing_rows import _production_lines


@pytest.mark.parametrize('close,last', [([2.0] * 5, 1.0), ([1.0, 2.0, 4.0, 4.0, 2.0], 0.6)])
def test_directive_percent_rank_uses_the_maximum_tie_rank(close, last):
    directive = 'rank:5'
    full = volas.DataFrame({'close': close})
    want = np.array([np.nan] * 4 + [last])
    rolling = full['close'].rolling(5).rank(method='max', pct=True)
    assert_exact(rolling, want, 'rolling maximum tie rank')
    assert_exact(full.exec(directive, dtype='float64'), rolling, 'batch')
    assert_exact(full[directive], rolling, 'first cache')

    head = volas.DataFrame({'close': close[:-1]})
    assert_exact(head[directive], want[:-1], 'cached warm-up')
    head.append(volas.DataFrame({'close': close[-1:]}))
    head.fulfill()
    assert_exact(head[directive], rolling, 'append')


def test_rolling_percent_rank_still_defaults_to_average_ties():
    close = volas.DataFrame({'close': [2.0] * 5})['close']
    assert_exact(close.rolling(5).rank(pct=True), np.array([np.nan] * 4 + [0.6]))


@pytest.mark.parametrize('inventory', [executable_lines, _production_lines])
def test_directive_inventory_covers_every_registered_command(inventory):
    assert {line.head.split('.', 1)[0] for line in inventory()} == set(volas_rs._directive_commands)


def test_mavp_fixture_frames_and_rows_use_the_inventory_period_bounds(monkeypatch):
    from test.harness.data import make_rows
    from test.harness.inventory import COMMAND_FIXTURES
    from test.harness.schedules import OHLCV, rows_of

    fixture = COMMAND_FIXTURES['mavp']
    name = fixture.operands[1]
    assert OHLCV.extras == ((name, 'float64'),)
    assert _fixture()[name].to_list()[:9] == [2., 3., 4., 5., 6., 7., 8., 9., 2.]

    monkeypatch.setitem(fixture.arguments, 'min_period', 4)
    monkeypatch.setitem(fixture.arguments, 'max_period', 6)
    assert _fixture()[name].to_list()[:4] == [4., 5., 6., 4.]
    expected = [6., 4., 5., 6.]
    assert [row[name] for row in make_rows(OHLCV, ('walk', 5), 4, None)] == expected
    assert [row[name] for row in rows_of('walk', 4, seed=5)] == expected


@pytest.mark.parametrize('inventory', [executable_lines, _production_lines])
@pytest.mark.parametrize('head,suffix', [
    ('beta', '@close,open'),
    ('correl', '@close,open'),
    ('mavp', '@close,periods'),
    ('repeat', '@(close > open)'),
])
def test_inventory_explicit_operands_execute_with_the_required_kind(inventory, head, suffix):
    by_head = {line.head: line for line in inventory()}
    assert head in by_head
    line = by_head[head]
    fixture = _fixture()
    assert '@' not in line.form
    assert line.series_suffix == suffix

    values = fixture.exec(line.form + line.series_suffix)
    assert values.shape == (len(fixture),)
    if head == 'repeat':
        assert values.dtype == np.dtype('bool')
        assert_exact(values, fixture.exec('close > open'))
    else:
        assert np.issubdtype(values.dtype, np.floating)
        assert np.isfinite(values[-1])
