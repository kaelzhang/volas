"""Regression coverage for numeric matching, missing ranks and window arithmetic."""
import numpy as np
import pandas as pd
import pytest

import volas


def series(values):
    return volas.DataFrame({'x': values})['x']


def bits_equal(actual, expected):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_array_equal(a[~np.isnan(a)].view('u8'), b[~np.isnan(b)].view('u8'))


def validity_and_bits_equal(actual, expected):
    assert [value is volas.NA for value in actual] == [value is volas.NA for value in expected]
    bits_equal([value for value in actual if value is not volas.NA],
               [value for value in expected if value is not volas.NA])


@pytest.mark.parametrize('dtype', [np.float64, np.float32, np.int64, np.int32])
def test_numeric_membership_and_replace_cross_dtype(dtype):
    s = series(np.array([1, 2], dtype=dtype))
    probe = 1.0 if np.issubdtype(dtype, np.integer) else 1
    actual = (s.isin([probe]).to_list(), s.replace(probe, 9).to_list())
    assert actual == ([True, False], [9, 2])


def test_numeric_membership_preserves_large_integer_identity():
    assert series([2**53, 2**53 + 1, 2**63 - 1]).isin([float(2**53), float(2**63)]).to_list() == [True, False, False]


def test_frame_replace_surfaces_matched_column_type_error_atomically():
    f = volas.DataFrame({'a': [1, 2], 'b': ['one', 'two']})
    before = f.to_pandas()
    with pytest.raises(TypeError):
        f.replace(1, 'bad')
    pd.testing.assert_frame_equal(f.to_pandas(), before)


@pytest.mark.parametrize('values', [[np.nan, np.nan], [1., 1.]])
def test_frame_mode_pads_all_missing_columns(values):
    f = volas.DataFrame({'a': values, 'b': [np.nan, np.nan]})
    pd.testing.assert_frame_equal(f.mode().to_pandas(), f.to_pandas().mode())


@pytest.mark.parametrize('method', ['average', 'min', 'max', 'first', 'dense'])
@pytest.mark.parametrize('ascending', [True, False])
@pytest.mark.parametrize('pct', [True, False])
@pytest.mark.parametrize('values', [[3., None, 1., np.nan, 3.], [np.nan, None], ['b', None, 'a', None, 'b']])
def test_rank_missing_ties_and_percentile(method, ascending, pct, values):
    kw = dict(method=method, ascending=ascending, pct=pct)
    actual = series(values).rank(**kw).to_list()
    labels = [i for i, value in enumerate(values) if value is not None and value == value]
    expected = pd.Series([values[i] for i in labels], dtype=object).rank(**kw).tolist()
    bits_equal([actual[i] for i in labels], expected)
    for value, rank in zip(values, actual):
        if value is None:
            assert rank is volas.NA
        elif value != value:
            assert isinstance(rank, float) and np.isnan(rank)
    for removed in ('keep', 'top', 'bottom'):
        with pytest.raises(TypeError, match='na_option'):
            series(values).rank(na_option=removed, **kw)


@pytest.mark.parametrize('scale', [1e100, 1e-100])
@pytest.mark.parametrize('adjust', [True, False])
def test_ewm_self_correlation_avoids_variance_product_range_loss(scale, adjust):
    s = series(np.array([1., 2., 3.]) * scale)
    validity_and_bits_equal(s.ewm(span=3, adjust=adjust).corr(s).to_list(), [volas.NA, 1., 1.])


def test_ewm_large_halflife_retains_small_positive_alpha():
    actual = series([0., 1e20]).ewm(halflife=1e20, adjust=False).mean().to_list()
    bits_equal(actual, [0., -np.expm1(-np.log(2.) / 1e20) * 1e20])


@pytest.mark.parametrize('kind', ['rolling', 'expanding'])
@pytest.mark.parametrize('method', ['sum', 'nunique'])
def test_empty_windows_with_zero_min_periods_return_identity(kind, method):
    s = series([None, None, 1.])
    w = s.rolling(2, min_periods=0, min_count=0) if kind == 'rolling' else s.expanding(min_periods=0, min_count=0)
    actual = getattr(w, method)().to_list()
    if method == 'sum':
        bits_equal(actual, [0., 0., 1.])
    else:
        assert actual == [0, 0, 1]


@pytest.mark.parametrize('method', ['mean', 'sum', 'var', 'std', 'cov', 'corr'])
@pytest.mark.parametrize('adjust', [True, False])
@pytest.mark.parametrize('ignore_na', [True, False])
def test_ewm_infinities_participate_and_true_gaps_recover(method, adjust, ignore_na):
    if method == 'sum' and not adjust:
        with pytest.raises(ValueError, match='adjust=False'):
            series([1., np.inf]).ewm(alpha=.5, adjust=False).sum()
        return
    kw = dict(alpha=.5, adjust=adjust, ignore_na=ignore_na)
    vs = series([1., np.inf, 3., -np.inf, 5., np.nan, 7.])
    vw = vs.ewm(**kw)
    actual = getattr(vw, method)(vs) if method in ('cov', 'corr') else getattr(vw, method)()
    if method in ('mean', 'sum'):
        expected = [1., np.inf, np.inf, np.nan, np.nan, np.nan, np.nan]
    else:
        expected = [volas.NA, *([np.nan] * 6)]
    validity_and_bits_equal(actual.to_list(), expected)

    values = [1., None, 3., None, 5., None, 7.]
    vs, ps = series(values), pd.Series(values)
    vw, pw = vs.ewm(**kw), ps.ewm(**kw)
    actual = getattr(vw, method)(vs) if method in ('cov', 'corr') else getattr(vw, method)()
    expected = getattr(pw, method)(ps) if method in ('cov', 'corr') else getattr(pw, method)()
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=1e-15, equal_nan=True)


@pytest.mark.parametrize('kind,method,expected,with_gaps', [
    ('rolling', 'max', [1., np.inf, np.inf, 3., 5.], [1., 1., 3., 3., 5.]),
    ('rolling', 'median', [1., np.inf, np.inf, -np.inf, -np.inf], [1., 1., 3., 3., 5.]),
    ('rolling', 'rank', [1., 2., 1., 1., 2.], [1., np.nan, 1., np.nan, 1.]),
    ('expanding', 'max', [1., np.inf, np.inf, np.inf, np.inf], [1., 1., 3., 3., 5.]),
    ('expanding', 'median', [1., np.inf, 3., 2., 3.], [1., 1., 2., 2., 3.]),
    ('expanding', 'rank', [1., 2., 2., 1., 4.], [1., np.nan, 2., np.nan, 3.]),
])
def test_window_infinities_are_ranked_and_true_gaps_match_pandas(kind, method, expected, with_gaps):
    vs = series([1., np.inf, 3., -np.inf, 5.])
    vw = vs.rolling(2, min_periods=1) if kind == 'rolling' else vs.expanding(1)
    validity_and_bits_equal(getattr(vw, method)().to_list(), expected)
    gaps = [1., None, 3., None, 5.]
    for s in (series(gaps), pd.Series(gaps)):
        window = s.rolling(2, min_periods=1) if kind == 'rolling' else s.expanding(1)
        bits_equal(getattr(window, method)().to_numpy(), with_gaps)


def test_frame_replace_leaves_unmatched_dtypes_unchanged():
    f = volas.DataFrame({'a': [1, 2], 'b': ['one', 'two']})
    assert f.replace(1, 9)['b'].to_list() == ['one', 'two']
    assert f.replace('one', 'new')['a'].to_list() == [1, 2]
    assert f.replace(7, 'bad')['a'].to_list() == [1, 2]
    assert series([1., np.nan]).replace(np.nan, 9).to_list() == [1., 9.]


@pytest.mark.parametrize('sign', [1., -1.])
def test_ewm_correlation_of_oppositely_scaled_columns(sign):
    x, y = series([1e100, 2e100, 3e100]), series(np.array([1e-100, 2e-100, 3e-100]) * sign)
    result = x.ewm(span=3).corr(y).to_list()
    assert result[0] is volas.NA
    np.testing.assert_allclose(result[1:], [sign, sign], rtol=1e-15, atol=0)


@pytest.mark.parametrize('kind', ['rolling', 'expanding'])
@pytest.mark.parametrize('method', ['mean', 'max', 'median', 'rank', 'var', 'std'])
def test_empty_windows_without_identity_stay_missing(kind, method):
    s = series([None, None])
    w = s.rolling(2, min_periods=0) if kind == 'rolling' else s.expanding(min_periods=0)
    assert getattr(w, method)().to_list() == [volas.NA, volas.NA]


@pytest.mark.parametrize('values', [[np.inf, -np.inf, np.nan, 2., 4.], [np.inf, -np.inf, np.nan]])
@pytest.mark.parametrize('min_periods', [0, 2, 4])
def test_ewm_infinities_count_toward_min_periods(values, min_periods):
    kw = dict(alpha=.25, min_periods=min_periods)
    expected = [volas.NA if i + 1 < min_periods else np.inf if i == 0 else np.nan
                for i in range(len(values))]
    validity_and_bits_equal(series(values).ewm(**kw).mean().to_list(), expected)
    gaps = [None if not np.isfinite(value) else value for value in values]
    bits_equal(series(gaps).ewm(**kw).mean().to_numpy(), pd.Series(gaps, dtype=float).ewm(**kw).mean().tolist())
