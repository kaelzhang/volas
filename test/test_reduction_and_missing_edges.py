import operator

import numpy as np
import pandas as pd
import pytest

import volas


@pytest.mark.parametrize('entry', ['frame', 'rolling', 'expanding', 'describe'])
def test_median_keeps_the_unit_residual_between_exact_middle_values(entry):
    # The endpoints sum to 1 exactly, but their difference rounds to 2**53.
    frame = volas.DataFrame({'x': [-2**52, 2**52 + 1]})
    series = frame['x']
    if entry == 'frame':
        actual = frame.median().loc['x']
    elif entry == 'rolling':
        actual = series.rolling(2).median().iloc[-1]
    elif entry == 'expanding':
        actual = series.expanding().median().iloc[-1]
    else:
        actual = series.describe().loc['50%']
    assert actual == 0.5


@pytest.mark.parametrize('entry', ['series', 'frame', 'all_cells', 'describe'])
def test_mean_keeps_a_tiny_term_after_a_finite_sum_overflows_and_cancels(entry):
    large, small = float.fromhex('0x1p+1023'), float.fromhex('0x1p-1012')
    frame = volas.DataFrame({'x': [large, large, -large, -large, small]})
    if entry == 'series':
        actual = frame['x'].mean()
    elif entry == 'frame':
        actual = frame.mean().loc['x']
    elif entry == 'all_cells':
        actual = frame.mean(axis=None)
    else:
        actual = frame.describe()['x'].loc['mean']
    assert actual == small / 5


@pytest.mark.parametrize('left,right,expected', [
    (1.0, 0.1, 9.0),
    (-1e-300, 1e300, -1.0),
    (1.0, -np.inf, -1.0),
    (np.inf, 2.0, np.nan),
    (-0.0, 2.0, -0.0),
    (1.0, -0.0, -np.inf),
    (np.nan, 0.0, np.nan),
])
def test_float_floor_division_corrects_the_rounded_division(left, right, expected):
    a = volas.DataFrame({'x': [left]})['x']
    b = volas.DataFrame({'x': [right]})['x']
    for result in (a // b, a // right, left // b, a // np.array([right])):
        actual = result.iloc[0]
        np.testing.assert_equal(actual, expected)
        if expected == 0.0:
            assert np.signbit(actual) == np.signbit(expected)


def test_float_floor_division_repairs_boundary_lanes_across_blocks():
    left = [np.nan, -np.inf, -1e308, -2.**52 + .5, -6., -1., -1e-300, -0.,
            0., 1e-300, 1., 6., 2.**52 - .5, 1e308, np.inf]
    right = [np.nan, -np.inf, -1e308, -1e300, -3., -1.1, -1., -.2, -.1, -1e-300,
             -0., 0., 1e-300, .1, .2, 1., 1.1, 3., 1e300, 1e308, np.inf]
    # Put the 315 edge pairs after an ordinary block, with an incomplete tail.
    x = np.concatenate((np.full(128, 2.5), np.repeat(left, len(right))))
    y = np.concatenate((np.ones(128), np.tile(right, len(left))))
    frame = volas.DataFrame({'x': x, 'y': y})
    with np.errstate(all='ignore'):
        expected = np.floor_divide(x, y)
    actual = (frame['x'] // frame['y']).to_numpy()
    nan = np.isnan(expected)
    np.testing.assert_array_equal(np.isnan(actual), nan)
    np.testing.assert_array_equal(actual[~nan].view('u8'), expected[~nan].view('u8'))


def test_rolling_median_preserves_equal_and_adjacent_middle_values():
    tiny = np.nextafter(0.0, 1.0)
    large = np.finfo(np.float64).max
    x = volas.DataFrame({'x': [-0.0, -0.0, 0.0, 0.0, tiny, 2 * tiny, large, large]})['x']
    actual = x.rolling(2).median().to_numpy()[1:]
    expected = np.array([-0.0, 0.0, 0.0, 0.0, 2 * tiny, large / 2, large])
    np.testing.assert_array_equal(actual.view('u8'), expected.view('u8'))


def test_logical_operators_keep_documented_truth_conversion_and_kleene_missing():
    frame = volas.DataFrame({'s': ['x', '', None], 'x': [2, 0, None]})
    with pytest.raises(TypeError, match='^bitwise operands require boolean or integer dtype$'):
        ~frame['s']
    assert (frame['x'] & 1).to_list() == [0, 0, volas.NA]
    with pytest.raises(ValueError, match='The truth value of a Series is ambiguous'):
        bool(frame['s'].iloc[:1])
    assert bool(frame['s'].iloc[0])


@pytest.mark.parametrize('values,expected', [([True], [True, False]), ([0, True], [True, True]), ([0.0, True], [True, True])])
def test_isin_matches_bool_and_numeric_zero_or_one_independently_of_probe_dtype(values, expected):
    frame = volas.DataFrame({'flag': [True, False], 'value': [1, 0]})
    assert frame['flag'].isin(values).to_list() == expected
    actual = frame.isin(values)
    assert actual['flag'].to_list() == expected
    assert actual['value'].to_list() == expected


@pytest.mark.parametrize('container', [list, tuple, set, np.array])
@pytest.mark.parametrize('value', ['a', volas.Timestamp('2024-01-01'), 1.5])
def test_replace_rejects_a_container_before_checking_for_matches(container, value):
    frame = volas.DataFrame({'x': [value]})
    for target in (frame, frame['x']):
        with pytest.raises(TypeError, match='expected a numeric, text, datetime or missing scalar'):
            target.replace(container([value]), value)


@pytest.mark.parametrize('nat', [pd.NaT, np.datetime64('NaT'), np.array(np.datetime64('NaT'))])
@pytest.mark.parametrize('op,value', [(operator.add, 1.5), (operator.mul, 2), (operator.floordiv, 2), (operator.and_, True)])
@pytest.mark.parametrize('reflected', [False, True])
def test_a_nat_scalar_cannot_supply_a_numeric_or_boolean_operand(nat, op, value, reflected):
    series = volas.DataFrame({'x': [value]})['x']
    with pytest.raises(TypeError, match='a datetime scalar requires a datetime column'):
        op(nat, series) if reflected else op(series, nat)


@pytest.mark.parametrize('nat', [pd.NaT, np.datetime64('NaT')])
def test_timestamp_keeps_the_documented_scalar_nat_ordering_error(nat):
    stamp = volas.Timestamp('2024-01-01')
    assert stamp != nat
    with pytest.raises(TypeError):
        stamp < nat


@pytest.mark.parametrize('format', [None, '%Y-%m-%d'])
def test_datetime_conversion_reads_nat_text_with_or_without_an_explicit_format(format):
    stamp = volas.Timestamp('2024-01-01', tz='UTC')
    assert volas.to_datetime(['2024-01-01', 'nAt'], format=format).to_list() == [stamp, volas.NA]


def test_csv_declared_datetime_reads_nat_text(tmp_path):
    path = tmp_path / 'dates.csv'
    path.write_text('t\n2024-01-01\nNaT\nnAt\n')
    stamp = volas.Timestamp('2024-01-01', tz='UTC')
    assert volas.read_csv(path, parse_dates=['t'])['t'].to_list() == [stamp, volas.NA, volas.NA]
    assert volas.read_csv(path, parse_dates=['t'], keep_default_na=False)['t'].to_list() == [
        stamp,
        volas.NA,
        volas.NA,
    ]


def test_datetime_cell_text_nat_can_be_written_and_used_as_a_replacement_key():
    stamp = volas.Timestamp('2024-01-01', tz='UTC')
    frame = volas.DataFrame({'t': [stamp]})
    frame.iat[0, 0] = 'NaT'
    assert frame['t'].to_list() == [volas.NA]
    assert frame.replace('NaT', stamp)['t'].to_list() == [stamp]
    assert frame['t'].fillna('NaT').to_list() == [volas.NA]
    with pytest.raises(ValueError):
        volas.Timestamp('NaT')


def test_datetime_comparison_with_nat_text_returns_nullable_na():
    series = volas.DataFrame({'t': [volas.Timestamp('2024-01-01')]})['t']
    assert operator.eq(series, '2024-01-01').to_list() == [True]
    for op in (operator.eq, operator.ne, operator.lt):
        result = op(series, 'NaT')
        assert result.dtype == 'bool'
        assert result.to_list() == [volas.NA]


@pytest.mark.parametrize('first,second', [
    (volas.Timestamp('2024-01-01', tz='UTC'), float('nan')),
    (np.float64('nan'), volas.Timestamp('2024-01-01', tz='UTC')),
    (pd.NaT, np.float32('nan')),
])
def test_valid_nan_cannot_populate_a_datetime_column(first, second):
    values = [first, second]
    if not any(isinstance(x, volas.Timestamp) for x in values):
        values.append(volas.Timestamp('2024-01-01', tz='UTC'))
    with pytest.raises(TypeError):
        volas.DataFrame({'t': values})
    expected = [x if isinstance(x, volas.Timestamp) else volas.NA for x in (first, second)]
    source = [x if isinstance(x, volas.Timestamp) else pd.NaT for x in (first, second)]
    series = volas.DataFrame({'t': source})['t']
    assert series.dtype == 'datetime64[ns]'
    assert series.to_list() == expected


@pytest.mark.parametrize('value,missing,probe', [
    (1.5, np.nan, np.nan),
    ('a', None, pd.NA),
    (volas.Timestamp('2024-01-01'), None, pd.NaT),
])
def test_isin_matches_missing_cells_when_the_probe_contains_a_missing_value(value, missing, probe):
    frame = volas.DataFrame({'x': [value, missing]})
    assert frame['x'].isin([probe]).to_list() == [False, True]
    assert frame.isin([probe])['x'].to_list() == [False, True]


def test_isin_distinguishes_a_nan_key_from_a_missing_key():
    frame = volas.DataFrame({'x': [1.0, None, np.nan]})
    for probe, expected in [(volas.NA, [False, True, False]), (np.nan, [False, False, True])]:
        assert frame['x'].isin([probe]).to_list() == expected
        assert frame.isin([probe])['x'].to_list() == expected


def test_frame_describe_includes_the_same_numeric_bool_summary_as_series():
    frame = volas.DataFrame({'b': [True, False]})
    actual = frame.describe()
    assert actual.shape == (8, 1)
    assert actual['b'].to_list() == frame['b'].describe().to_list()
    assert actual['b'].loc['mean'] == 0.5


@pytest.mark.parametrize('operation,values', [
    ('var', [np.nan]),
    ('std', [np.nan]),
    ('sem', [np.nan]),
    ('skew', [np.nan, 2.0]),
    ('kurt', [3.0, None, np.nan, 1.0]),
])
def test_a_valid_nan_precedes_the_statistic_sample_minimum(operation, values):
    frame = volas.DataFrame({'x': values})
    series = getattr(frame['x'], operation)
    columns = getattr(frame, operation)

    assert np.isnan(series())
    assert np.isnan(columns(axis=None))
    result = columns()
    assert result.isna().to_list() == [False]
    assert result.isnan().to_list() == [True]

    for opts in (
        {'min_count': len(values) + 1},
        {'min_count': len(values) + 1, 'nan_policy': 'raise'},
        {'nan_policy': 'omit'},
    ):
        assert series(**opts) is volas.NA
        assert columns(axis=None, **opts) is volas.NA
        assert columns(**opts).isna().to_list() == [True]

    if None in values:
        assert series(skipna=False) is volas.NA
        assert columns(axis=None, skipna=False) is volas.NA
        assert columns(skipna=False).isna().to_list() == [True]

    for reduce in (series, columns, lambda **opts: columns(axis=None, **opts)):
        with pytest.raises(ValueError, match='reduction input contains NaN'):
            reduce(nan_policy='raise')


@pytest.mark.parametrize('operation', ['corr', 'cov'])
def test_a_single_nan_pair_propagates_as_valid_nan(operation):
    frame = volas.DataFrame({'x': [np.nan], 'y': [4.0]})
    pair = getattr(frame['x'], operation)
    matrix = getattr(frame, operation)

    assert np.isnan(pair(frame['y']))
    assert matrix()['x'].isna().to_list() == [False, False]
    assert matrix()['x'].isnan().to_list() == [True, True]
    assert matrix()['y'].isna().to_list() == [False, True]
    assert matrix()['y'].isnan().to_list() == [True, False]
    for opts in ({'min_count': 2}, {'min_count': 2, 'nan_policy': 'raise'}, {'nan_policy': 'omit'}):
        assert pair(frame['y'], **opts) is volas.NA
        assert matrix(**opts)['x'].isna().to_list() == [True, True]
    with pytest.raises(ValueError, match='reduction input contains NaN'):
        pair(frame['y'], nan_policy='raise')
    with pytest.raises(ValueError, match='reduction input contains NaN'):
        matrix(nan_policy='raise')


@pytest.mark.parametrize('values,expected', [
    ([np.finfo('float64').max, -np.finfo('float64').max], np.finfo('float64').max),
    ([float.fromhex('0x0.0000000000001p-1022'), 0.0, 0.0], 0.0),
    ([0.0, 1.0, 2.0], float.fromhex('0x1.279a74590331cp-1')),
])
def test_sem_rounds_the_final_result_at_the_edges_and_keeps_ordinary_rounding(values, expected):
    frame = volas.DataFrame({'x': values})
    for actual in (frame['x'].sem(), frame.sem().loc['x'], frame.sem(axis=None)):
        assert float(actual).hex() == float(expected).hex()
