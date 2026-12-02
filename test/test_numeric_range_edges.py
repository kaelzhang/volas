"""A finite input never reads as a wrong number because of where its magnitude put a sum.

Prices near 1e±180 have squares outside the float range, and near 1e308 a window's sum
is: the mean, deviation, band, correlation or fit of such windows is still the number
exact arithmetic gives — the ordinary result scaled by the statistic's own degree. Every
case holds on a full computation and on rows appended one at a time.
"""

import math

import numpy as np
import pytest

from volas import DataFrame

N = 80
_rng = np.random.default_rng(11)
BASE = {
    'close': 100.0 + np.cumsum(_rng.standard_normal(N)),
    'other': 50.0 + np.cumsum(_rng.standard_normal(N)),
}
BASE['high'] = BASE['close'] + 1.0 + _rng.uniform(0, 1, N)
BASE['low'] = BASE['close'] - 1.0 - _rng.uniform(0, 1, N)
EXPONENTS = [1016, 600, 300, -300, -600, -960]

# directive, its degree in the scale of its inputs
DIRECTIVES = [
    ('ma:5', 1), ('ma:5,0', 1), ('ma:5,2', 1), ('ma:5,5', 1), ('wma:5', 1), ('trima:5', 1),
    ('boll', 1), ('boll.upper', 1), ('boll.lower', 1), ('bbw', 0),
    ('stddev:5', 1), ('var:5', 2), ('sem:5', 1), ('skew:5', 0), ('kurt:5', 0),
    ('linearreg:5', 1), ('linearreg_slope:5', 1), ('linearreg_intercept:5', 1), ('tsf:5', 1),
    ('correl:5@close,other', 0), ('dpo:5', 1), ('bias:5', 0),
]


def _scaled(e, columns=('close', 'other', 'high', 'low')):
    return {k: (np.ldexp(v, e) if k in columns else v.copy()) for k, v in BASE.items()}


def _batch(data, directive):
    return np.asarray(DataFrame(data).exec(directive, dtype='float64'), dtype='float64')


def _appended(data, directive, head=30):
    df = DataFrame({k: v[:head] for k, v in data.items()})
    df[directive]
    for i in range(head, N):
        df.append({k: float(v[i]) for k, v in data.items()})
    return np.asarray(df[directive].to_numpy(), dtype='float64')


def _follows(got, base, e, degree, what):
    with np.errstate(all='ignore'):
        want = np.ldexp(base, e * degree)
    asked = np.isfinite(base) & np.isfinite(want) & ((base == 0) | (np.abs(want) >= 2.3e-308))
    assert np.array_equal(np.isnan(got), np.isnan(base)), what
    assert asked.any() or degree == 2, what
    np.testing.assert_allclose(got[asked], want[asked], rtol=1e-11, atol=0, err_msg=what)


@pytest.mark.parametrize('directive,degree', DIRECTIVES)
@pytest.mark.parametrize('e', EXPONENTS)
def test_a_directive_follows_the_scale_of_its_inputs(directive, degree, e):
    base = _batch(BASE, directive)
    data = _scaled(e)
    _follows(_batch(data, directive), base, e, degree, f'{directive} at 2^{e}')
    appended = _appended(data, directive)
    _follows(appended, base, e, degree, f'{directive} at 2^{e}, appended')


@pytest.mark.parametrize('ex,ey', [(600, -600), (-600, 600), (-960, 0), (0, 600), (1016, -960)])
def test_a_correlation_does_not_depend_on_either_scale(ex, ey):
    base = _batch(BASE, 'correl:5@close,other')
    data = {**_scaled(ex, ('close',)), 'other': np.ldexp(BASE['other'], ey)}
    for got in (_batch(data, 'correl:5@close,other'), _appended(data, 'correl:5@close,other')):
        np.testing.assert_allclose(got, base, rtol=1e-11, atol=0, equal_nan=True)


def test_the_window_sum_of_the_largest_floats_has_a_mean():
    df = DataFrame({'close': [1e308, 1e308, 1.5e308, -1e308]})
    assert df['ma:2'].to_list()[1:] == [1e308, 1.25e308, 2.5e307]
    assert df['boll:2'].to_list()[1:] == [1e308, 1.25e308, 2.5e307]
    assert df['wma:2'].to_list()[1] == 1e308
    df.append({'close': 1e308})
    assert df['ma:2'].to_list()[-1] == 0.0


def test_a_window_too_small_to_square_is_not_a_constant_window():
    tiny = [1e-200, 2e-200, 4e-200, 3e-200, 7e-200, 5e-200]
    flat = [3e-200] * 6
    df = DataFrame({'x': tiny, 'y': [2.0, 1.0, 4.0, 5.0, 6.0, 9.0], 'flat': flat, 'zero': [0.0] * 6})
    unit = DataFrame({'x': [1.0, 2.0, 4.0, 3.0, 7.0, 5.0], 'y': df['y'].to_list()})
    np.testing.assert_allclose(df.exec('correl:3@x,y'), unit.exec('correl:3@x,y'), rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(df.exec('stddev:3@x'), np.asarray(unit.exec('stddev:3@x')) * 1e-200, rtol=1e-12, equal_nan=True)
    # constant windows stay exactly flat, at a tiny level and at zero
    for column in ('flat', 'zero'):
        assert df.exec(f'stddev:3@{column}').tolist()[2:] == [0.0] * 4
        assert df.exec(f'var:3@{column}').tolist()[2:] == [0.0] * 4
        assert df.exec(f'correl:3@{column},y').tolist()[2:] == [0.0] * 4   # TA-Lib CORREL of a constant side
        assert df[column].rolling(3).std().to_list()[2:] == [0.0] * 4


STATS = [
    ('var', 2), ('std', 1), ('sem', 1), ('skew', 0), ('kurt', 0),
]


@pytest.mark.parametrize('e', EXPONENTS)
def test_series_and_window_statistics_follow_the_scale(e):
    base, data = DataFrame(BASE), DataFrame(_scaled(e))
    for name, degree in STATS:
        want = getattr(base['close'], name)()
        got = getattr(data['close'], name)()
        with np.errstate(all='ignore'):
            scaled = float(np.ldexp(want, e * degree))
        if math.isfinite(scaled) and abs(scaled) >= 2.3e-308:
            assert got == pytest.approx(scaled, rel=1e-11), f'Series.{name} at 2^{e}'
        for kind in ('rolling', 'expanding'):
            make = (lambda s: s.rolling(5)) if kind == 'rolling' else (lambda s: s.expanding())
            want = np.asarray(getattr(make(base['close']), name)().to_list(), dtype='float64')
            got = np.asarray(getattr(make(data['close']), name)().to_list(), dtype='float64')
            _follows(got, want, e, degree, f'{kind}.{name} at 2^{e}')
    want = np.asarray(base['close'].ewm(span=5).std().to_list(), dtype='float64')
    _follows(np.asarray(data['close'].ewm(span=5).std().to_list(), dtype='float64'), want, e, 1, f'ewm.std at 2^{e}')
    want = np.asarray(base['close'].ewm(span=5).corr(base['other']).to_list(), dtype='float64')
    got = np.asarray(data['close'].ewm(span=5).corr(base['other']).to_list(), dtype='float64')
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=0, equal_nan=True, err_msg=f'ewm.corr at 2^{e}')
    assert data.std()['close'] == data['close'].std()


def test_an_ewm_variance_of_zero_is_a_constant_series_only():
    tiny = DataFrame({'a': [1e-200, 2e-200, 1.5e-200, 3e-200], 'b': [2e-200] * 4})
    assert tiny['a'].ewm(alpha=0.5).corr(tiny['a']).to_list()[1:] == [1.0, 1.0, 1.0]
    assert all(math.isnan(v) for v in tiny['b'].ewm(alpha=0.5).corr(tiny['a']).to_list())
    assert tiny['b'].ewm(alpha=0.5).std().to_list()[1:] == [0.0, 0.0, 0.0]
    assert all(v > 0 for v in tiny['a'].ewm(alpha=0.5).std().to_list()[1:])


def test_a_whole_column_correlation_keeps_an_infinity_as_a_value():
    """Whole-column reductions follow IEEE (as `sum` and `mean` do, and as pandas does):
    a pair holding an infinity has no finite moments. Window computations drop it."""
    inf = float('inf')
    df = DataFrame({'x': [1.0, 2.0, 4.0, inf, 3.0], 'y': [1.0, 3.0, 2.0, 5.0, 4.0]})
    assert math.isnan(df['x'].corr(df['y'])) and math.isnan(df['y'].corr(df['x']))
    assert math.isnan(df['x'].cov(df['y'])) and df['x'].sum() == inf
    clean = DataFrame({'x': [1.0, 2.0, 4.0, float('nan'), 3.0], 'y': df['y'].to_list()})
    rolled = df['x'].rolling(5, min_periods=3).corr(df['y']).to_list()
    assert rolled[-1] == clean['x'].rolling(5, min_periods=3).corr(clean['y']).to_list()[-1]
    assert math.isfinite(rolled[-1])


def test_window_correlation_is_invariant_when_cross_products_underflow():
    x = [3e-154, -3e-154, 1e-171, -1e-171]
    y = [1e-171, -1e-171, 3e-154, -3e-154]
    frame = DataFrame({'x': x, 'y': y})
    scaled = DataFrame({'x': np.ldexp(x, 512), 'y': np.ldexp(y, 512)})
    expected = frame['x'].corr(frame['y'])
    assert expected == pytest.approx(2 / 3 * 1e-17, rel=1e-14, abs=0)
    for data in (frame, scaled):
        left, right = data['x'], data['y']
        rolling = left.rolling(4).corr(right).to_numpy()
        expanding = left.expanding(min_periods=4).corr(right).to_numpy()
        np.testing.assert_array_equal(rolling, expanding)
        assert np.isnan(rolling[:3]).all()
        assert rolling[3] == pytest.approx(expected, rel=1e-14, abs=0)


@pytest.mark.parametrize('major_exp,minor_exp', [(-400, -630), (-400, -676), (-200, -880)])
@pytest.mark.parametrize('mode', ['rolling', 'expanding', 'whole'])
def test_pearson_correlation_recovers_tiny_cross_terms_with_trusted_variances(major_exp, minor_exp, mode):
    major, minor = math.ldexp(1.0, major_exp), math.ldexp(1.0, minor_exp)
    frame = DataFrame({'x': [major, -major, minor, -minor],
                       'y': [minor, -minor, major, -major]})
    # The denominator's minor squared term is below half an ulp.
    expected = math.ldexp(1.0, minor_exp - major_exp + 1)
    left, right = frame['x'], frame['y']
    if mode == 'rolling':
        actual = left.rolling(4).corr(right).to_numpy()[-1]
    elif mode == 'expanding':
        actual = left.expanding(min_periods=4).corr(right).to_numpy()[-1]
    else:
        actual = left.corr(right)
    assert actual == expected
