"""Period folds skip NA, propagate valid NaN and include signed infinities."""
import numpy as np
import pandas as pd
import pytest
import volas

from .exact import assert_exact


def frame(values, start=0, dtype='float64', **kwargs):
    index = pd.date_range('2024-01-01', periods=start + len(values), freq='min')[start:]
    payload = np.asarray([0 if value is None else value for value in values], dtype=dtype)
    mask = [value is None for value in values]
    return volas.DataFrame({'value': np.ma.array(payload, mask=mask)}, index=index, **kwargs)


def assert_bucket(series, values, dtype, agg):
    from .harness.ledger import _aggregate

    expected = _aggregate(agg, values)
    assert series.dtype == dtype
    value = series.iloc[0]
    if expected is None:
        assert value is volas.NA
    else:
        assert series.notna().iloc[0]
        assert_exact(np.asarray([value], dtype=dtype), np.asarray([expected], dtype=dtype))


@pytest.mark.parametrize('dtype', ['float64', 'float32'])
@pytest.mark.parametrize('agg', ['first', 'last', 'max', 'min', 'sum'])
@pytest.mark.parametrize('bad', [None, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('position', [0, 1, 2])
def test_every_aggregation_path_preserves_participation(dtype, agg, bad, position):
    values = [-0.0, 2.0, 3.0]
    values[position] = bad
    spec = {'value': agg}
    raw = frame(values, dtype=dtype)
    # Raw storage remains an exact snapshot, including infinities and signed zeros.
    assert_exact(raw['value'].to_numpy(), np.asarray(values, dtype=dtype))
    assert raw['value'].isna().to_list() == [value is None for value in values]
    assert_bucket(raw.cumulate('5m', cumulators=spec)['value'], values, dtype, agg)
    live = frame([], dtype=dtype).cumulate('5m', cumulators=spec)
    for i, value in enumerate(values):
        live.append(frame([value], i, dtype))
        expected = raw.iloc[:i + 1].cumulate('5m', cumulators=spec)['value'].to_numpy()
        assert_exact(live['value'].to_numpy(), expected)
        assert_bucket(live['value'], values[:i + 1], dtype, agg)
        # Re-send the current fine bar, then restore: exercises both checkpoints.
        live.append(frame([bad], i, dtype))
        assert_bucket(live['value'], values[:i] + [bad], dtype, agg)
        live.append(frame([value], i, dtype))
        assert_exact(live['value'].to_numpy(), expected)
    live.append(frame([4.0], 5, dtype))
    assert_bucket(live['value'], values, dtype, agg)
    assert live['value'].iloc[1] == 4.0


@pytest.mark.parametrize('dtype', ['float64', 'float32'])
def test_finite_sum_overflow_is_an_ieee_intermediate(dtype):
    maximum = np.finfo(dtype).max
    spec = {'value': 'sum'}
    raw = frame([maximum, maximum, -maximum], dtype=dtype)
    live = raw.iloc[:2].cumulate('5m', cumulators=spec)
    live.append(frame([-maximum], 2, dtype))
    assert live['value'].iloc[0] == maximum
    assert_exact(live['value'].to_numpy(), raw.cumulate('5m', cumulators=spec)['value'].to_numpy())
    live.append(frame([np.inf], 2, dtype))
    assert np.isposinf(live['value'].iloc[0])
    live.append(frame([-maximum], 2, dtype))
    assert live['value'].iloc[0] == maximum


@pytest.mark.parametrize('agg', ['first', 'last', 'max', 'min', 'sum'])
@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('position', [0, 1, 2])
def test_independent_aggregation_oracle_uses_the_nonfinite_input_contract(agg, bad, position):
    from .harness.ledger import _aggregate
    values = [1.0, 2.0, 3.0]
    values[position] = float(bad)
    answer = _aggregate(agg, values)
    if np.isnan(bad):
        assert np.isnan(answer)
    else:
        expected = {'first': values[0], 'last': values[-1], 'max': max(values), 'min': min(values), 'sum': bad}
        assert answer == expected[agg]


def test_independent_aggregation_oracle_keeps_ieee_intermediates():
    from .harness.ledger import _aggregate
    maximum = float(np.finfo('float64').max)
    assert _aggregate('sum', [maximum, maximum, -maximum]) == maximum


@pytest.mark.parametrize('dtype', ['float64', 'float32'])
@pytest.mark.parametrize('agg', ['first', 'last', 'max', 'min', 'sum'])
@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('entry', ['seed', 'write'])
@pytest.mark.parametrize('copy', [False, True])
def test_unreduced_tf_input_enters_the_aggregation_owner(dtype, agg, bad, entry, copy):
    spec = {'value': agg}
    if entry == 'seed':
        live = frame([bad], dtype=dtype, time_frame='5m', cumulators=spec)
    else:
        live = frame([1.0], dtype=dtype).cumulate('5m', cumulators=spec)
        live.iloc[0, 0] = bad
    if copy:
        live = live.cumulate('5m', cumulators=spec)
    raw = frame([bad, 2.0], dtype=dtype)
    live.append(frame([2.0], 1, dtype))
    expected = raw.cumulate('5m', cumulators=spec)['value'].to_numpy()
    assert_exact(live['value'].to_numpy(), expected)
    live.append(frame([2.0], 1, dtype))
    assert_exact(live['value'].to_numpy(), expected)
    # Correct the initial input before appending: a one-bar resend replaces it.
    repaired = frame([bad], dtype=dtype, time_frame='5m', cumulators=spec)
    repaired.append(frame([-0.0], 0, dtype))
    repaired.append(frame([2.0], 1, dtype))
    assert_exact(repaired['value'].to_numpy(),
                 frame([-0.0, 2.0], dtype=dtype).cumulate('5m', cumulators=spec)['value'].to_numpy())


@pytest.mark.parametrize('dtype', ['float64', 'float32'])
@pytest.mark.parametrize('entry', ['seed', 'write'])
@pytest.mark.parametrize('copy', [False, True])
def test_unreduced_finite_seed_keeps_sum_overflow(dtype, entry, copy):
    maximum = np.finfo(dtype).max
    spec = {'value': 'sum'}
    if entry == 'seed':
        live = frame([maximum], dtype=dtype, time_frame='5m', cumulators=spec)
    else:
        live = frame([1.0], dtype=dtype).cumulate('5m', cumulators=spec)
        live.iloc[0, 0] = float(maximum)
    if copy:
        live = live.cumulate('5m', cumulators=spec)
    for minute, value in [(1, maximum), (2, -maximum), (2, -maximum)]:
        live.append(frame([value], minute, dtype))
        raw = frame([maximum, maximum, -maximum][:minute + 1], dtype=dtype)
        assert_exact(live['value'].to_numpy(), raw.cumulate('5m', cumulators=spec)['value'].to_numpy())
        expected = np.inf if minute == 1 else maximum
        assert live['value'].iloc[0] == expected


@pytest.mark.parametrize('dtype', ['float64', 'float32'])
@pytest.mark.parametrize('agg', ['first', 'last', 'max', 'min', 'sum'])
def test_missing_accumulator_fold_keeps_the_shared_dlpack_buffer(dtype, agg):
    stamps = pd.date_range('2024-01-01', periods=4, freq='D')
    live = volas.DataFrame({'v': np.array([1., 2., 3., np.nan], dtype=dtype)},
                           index=stamps).cumulate('1d', cumulators={'v': agg})
    snapshot = np.from_dlpack(live['v'])
    pointer = snapshot.ctypes.data
    live.append(volas.DataFrame({'v': np.array([4.], dtype=dtype)},
                                index=[stamps[-1] + pd.Timedelta(minutes=1)]))
    current = np.from_dlpack(live['v'])
    assert current.ctypes.data == pointer
    np.testing.assert_array_equal(current, snapshot)
