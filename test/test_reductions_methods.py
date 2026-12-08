"""pandas-parity for the count / nunique / unique / sort_values / head / tail
methods (the NA-aware reductions the review flagged as missing).

Count and nunique exclude NA by default. Unique retains NA and IEEE NaN as
separate keys. Sorting puts NaN and NA after finite values in either direction.
"""

import math

import numpy as np
import pandas as pd
import pytest
import volas
from volas import DataFrame


def _s(data, dtype=None):
    return DataFrame({'a': np.array(data, dtype=dtype) if dtype is not None else data})['a']


# --- count -------------------------------------------------------------------

def test_series_count_parity():
    for data in ([1.0, None, 3.0, None, 5.0], [5.0, 5.0, 5.0], [None]):
        assert _s(data).count() == int(pd.Series(data).count())
    assert _s([3.0, volas.NA, float('nan'), 1.0]).count() == 3
    # int / str / bool with NA (volas keeps dtype + validity)
    assert DataFrame({'a': [1, None, 3]})['a'].count() == 2
    assert DataFrame({'a': ['x', None, 'y']})['a'].count() == 2
    assert DataFrame({'a': [True, None, False, True]})['a'].count() == 3


def test_dataframe_count():
    df = DataFrame({'a': [1.0, None, 3.0], 'b': [1, 2, 3], 's': ['x', None, 'z']})
    c = df.count()
    assert list(np.asarray(c.index)) == ['a', 'b', 's']
    assert list(np.asarray(c.to_numpy())) == [2, 3, 2]
    assert c.dtype == 'int64'


# --- nunique -----------------------------------------------------------------

def test_series_nunique_parity():
    for data in ([1.0, 1.0, None, 2.0, None], [3.0, 3.0, 3.0]):
        assert _s(data).nunique() == int(pd.Series(data).nunique())
    s = _s([1.0, float('nan'), volas.NA, float('nan'), 2.0])
    assert s.nunique() == 3 and len(s.unique()) == 4
    assert DataFrame({'a': ['a', 'b', 'a', None]})['a'].nunique() == 2
    assert DataFrame({'a': [1, 1, 2, None, 3]})['a'].nunique() == 3


# --- unique ------------------------------------------------------------------

def test_series_unique_int_order():
    # appearance order, no NA -> a Series keeping int64
    u = _s([3, 1, 3, 1, 2]).unique()
    assert u.dtype == 'int64' and u.to_list() == [3, 1, 2]


def test_series_unique_keeps_one_na_slot():
    u = _s([2.0, volas.NA, 2.0, 1.0, volas.NA]).unique()
    assert u.to_list()[0] == 2.0 and u.to_list()[2] == 1.0 and len(u) == 3
    assert u.isna().to_list() == [False, True, False]


def test_series_unique_string():
    assert _s(['b', 'a', 'b', 'c']).unique().to_list() == ['b', 'a', 'c']


# --- sort_values -------------------------------------------------------------

def test_series_sort_values_na_last_both_directions():
    s = _s([3.0, volas.NA, float('nan'), 1.0])
    asc = s.sort_values()
    assert asc.to_list()[:2] == [1.0, 3.0]
    assert list(np.asarray(asc.index)) == [3, 0, 2, 1]
    desc = s.sort_values(ascending=False)
    assert desc.to_list()[:2] == [3.0, 1.0]
    assert list(np.asarray(desc.index)) == [0, 3, 2, 1]
    for result in (asc, desc):
        assert result.isna().to_list() == [False, False, False, True]
        assert result.isnan().to_list() == [False, False, True, False]
        assert result.iloc[3] is volas.NA
    assert s.nlargest(4).to_list() == [3.0, 1.0]
    assert s.nsmallest(4).to_list() == [1.0, 3.0]


def test_series_sort_values_is_stable():
    # equal keys keep their original relative order (stable sort)
    DataFrame({'a': [1, 1, 1], 'k': [10, 20, 30]})['k']
    # sort the 'a' column (all equal) -> index order preserved
    a = DataFrame({'a': [2, 2, 1]})['a'].sort_values()
    assert list(np.asarray(a.index)) == [2, 0, 1]  # the 1 first, then the two 2s in order


def test_series_sort_values_string():
    s = _s(['banana', 'apple', 'cherry'])
    assert s.sort_values().to_list() == ['apple', 'banana', 'cherry']


# --- head / tail -------------------------------------------------------------

def test_series_head_tail():
    s = _s([0, 1, 2, 3, 4, 5, 6])
    assert list(np.asarray(s.head(3).to_numpy())) == [0, 1, 2]
    assert list(np.asarray(s.tail(2).to_numpy())) == [5, 6]
    assert list(np.asarray(s.head().to_numpy())) == [0, 1, 2, 3, 4]   # default n=5
    assert list(np.asarray(s.tail().to_numpy())) == [2, 3, 4, 5, 6]
    assert list(np.asarray(s.tail(2).index)) == [5, 6]               # index sliced too
    assert list(np.asarray(s.head(99).to_numpy())) == [0, 1, 2, 3, 4, 5, 6]  # n > len


def test_tail_preserves_range_index_offset():
    # a RangeIndex tail keeps the absolute labels (offset), not a reset 0.. — both
    # for DataFrame.tail and Series.tail (Index::slice materializes a non-zero start)
    df = DataFrame({'a': [0, 1, 2, 3, 4, 5, 6]})
    assert list(np.asarray(df.tail(2).index)) == [5, 6]
    assert list(np.asarray(df['a'].tail(2).index)) == [5, 6]
    assert list(np.asarray(df.head(3).index)) == [0, 1, 2]  # head (start 0) unchanged


# --- every storage dtype exercises its group / compare arm --------------------

def test_nunique_unique_all_dtypes():
    assert _s([2.0, 1.0, 2.0], np.float32).nunique() == 2
    u32 = _s([2.0, 1.0, 2.0], np.float32).unique()
    assert u32.dtype == 'float32' and u32.to_list() == [2.0, 1.0]    # dtype preserved
    assert _s([2, 1, 2], np.int32).nunique() == 2
    ui32 = _s([2, 1, 2], np.int32).unique()
    assert ui32.dtype == 'int32' and ui32.to_list() == [2, 1]
    assert DataFrame({'a': [True, False, True, True]})['a'].nunique() == 2
    ub = DataFrame({'a': [True, False, True]})['a'].unique()
    assert ub.dtype == 'bool' and ub.to_list() == [True, False]
    dt = _s(['2021-01-02', '2021-01-01', '2021-01-02'], 'datetime64[ns]')
    assert dt.nunique() == 2
    u = dt.unique().to_list()
    utc = lambda t: volas.Timestamp(t, tz='UTC')  # noqa: E731 — column cells are UTC
    assert u[0] == utc('2021-01-02') and u[1] == utc('2021-01-01') and len(u) == 2


def test_sort_values_all_dtypes():
    assert _s([3.0, 1.0, 2.0], np.float32).sort_values().to_list() == [1.0, 2.0, 3.0]
    assert _s([3, 1, 2], np.int32).sort_values().to_list() == [1, 2, 3]
    assert DataFrame({'a': [True, False, True]})['a'].sort_values().to_list() == [False, True, True]
    dt = _s(['2021-01-03', '2021-01-01', '2021-01-02'], 'datetime64[ns]')
    assert dt.sort_values().to_list() == [
        volas.Timestamp(t, tz='UTC') for t in ('2021-01-01', '2021-01-02', '2021-01-03')]


def test_sort_values_multiple_na_compare_each_other():
    # two+ NA values must both sink last (exercises the NA-vs-NA compare branch)
    s = _s([3.0, volas.NA, 1.0, volas.NA, 2.0])
    asc = s.sort_values()
    assert asc.to_list()[:3] == [1.0, 2.0, 3.0]
    assert asc.isna().to_list() == [False, False, False, True, True]


def test_nunique_unique_canonicalize_zero():
    # +0.0 and -0.0 are one value (pandas), and 0.0 participates as a real group
    s = _s([0.0, -0.0, 1.0, 0.0])
    assert s.nunique() == 2                         # {0.0, 1.0}
    u = s.unique().to_list()
    assert u[0] == 0.0 and u[1] == 1.0 and len(u) == 2
    reverse = _s([-0.0, 0.0]).unique()
    assert np.signbit(reverse.iloc[0]) and len(reverse) == 1


def test_constant_sample_has_exactly_zero_dispersion():
    # 101.37 is not exactly representable: a sum/n mean leaves a residue that the
    # deviations must not see. pandas' exact-constant results (2.0 * 20) are the oracle.
    want = pd.Series([2.0] * 20)
    for x in ([101.37] * 20, [2.0] * 20):
        s = _s(x)
        df = DataFrame({'a': x, 'b': x})
        for m in ('var', 'std', 'sem', 'skew', 'kurt'):
            assert getattr(s, m)() == getattr(want, m)() == 0.0, m
            assert getattr(df, m)().to_list() == [0.0, 0.0], m
        assert s.cov(s) == 0.0
        assert np.isnan(s.corr(s))


def test_median_and_quantile_of_extreme_finite_values_do_not_overflow():
    s = _s([-1e308, 1e308])
    assert s.median() == 0.0 and s.quantile(0.5) == 0.0 and s.quantile(0.25) == -5e307
    assert DataFrame({'a': [-1e308, 1e308]}).median().to_list() == [0.0]
    assert DataFrame({'a': [-1e308, 1e308]}).quantile(0.5).to_list() == [0.0]
    assert _s([1e308, 1e308]).median() == 1e308


def test_interpolation_between_extreme_finite_values_does_not_overflow():
    got = _s([-1e308, None, None, None, 1e308]).interpolate().to_list()
    assert got == [-1e308, -5e307, 0.0, 5e307, 1e308]
    rev = _s([1e308, None, None, None, -1e308]).interpolate().to_list()
    assert rev == [1e308, 5e307, 0.0, -5e307, -1e308]


def _exact_linear_interpolate(values):
    from fractions import Fraction

    out = list(values)
    last = None
    for i, val in enumerate(values):
        if val is not None and not (isinstance(val, float) and math.isnan(val)):
            if last is not None and i > last + 1:
                a, b = Fraction(values[last]), Fraction(val)
                gap = i - last
                for k in range(last + 1, i):
                    t = k - last
                    out[k] = float(((gap - t) * a + t * b) / gap)
            last = i
    return out


@pytest.mark.parametrize("values", [
    pytest.param([0.0] + [None] * 7 + [4 * float.fromhex("0x0.0000000000001p-1022")], id="subnormal-forward"),
    pytest.param([4 * float.fromhex("0x0.0000000000001p-1022")] + [None] * 7 + [0.0], id="subnormal-reverse"),
    pytest.param([float(-(2**52)), None, float(2**52 + 1)], id="cancelling-midpoint-forward"),
    pytest.param([float(2**52 + 1), None, float(-(2**52))], id="cancelling-midpoint-reverse"),
    pytest.param([0.1, None, None, 0.3], id="non-pow2-decimal-forward"),
    pytest.param([0.3, None, None, 0.1], id="non-pow2-decimal-reverse"),
    pytest.param([1.0, None, None, None, None, None, None, 2.0], id="gap-7"),
    pytest.param([1.5, None, None, 1.5], id="equal-endpoints"),
    pytest.param([-0.0, None, -0.0], id="negative-zero-endpoints"),
])
def test_interpolation_finite_endpoints_match_exact_fraction(values):
    expected = _exact_linear_interpolate(values)
    df = DataFrame({"x": values})
    series_got = df["x"].interpolate().to_list()
    frame_got = df.interpolate()["x"].to_list()
    for got in (series_got, frame_got):
        assert len(got) == len(expected)
        for actual, want in zip(got, expected, strict=True):
            assert actual.hex() == want.hex(), f"{actual!r} != {want!r}"


@pytest.mark.parametrize("left,right,expected", [
    (float("inf"), 1.0, float("inf")),
    (1.0, float("inf"), float("inf")),
    (float("inf"), float("inf"), float("inf")),
    (float("inf"), float("-inf"), float("nan")),
    (float("-inf"), 1.0, float("-inf")),
    (1.0, float("-inf"), float("-inf")),
    (float("-inf"), float("-inf"), float("-inf")),
    (float("-inf"), float("inf"), float("nan")),
])
def test_interpolation_infinite_endpoints_match_pandas(left, right, expected):
    df = DataFrame({"x": [left, None, right]})
    for got in (df["x"].interpolate().to_list(), df.interpolate()["x"].to_list()):
        mid = got[1]
        if math.isnan(expected):
            assert math.isnan(mid)
        else:
            assert mid == expected
