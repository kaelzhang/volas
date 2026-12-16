"""Series methods added for pandas parity (OHLCV-relevant convenience):
shape, fillna, ffill, bfill, astype, cumsum, round, abs, clip, quantile, idxmax/idxmin.

Numeric results are checked against pandas where a parity oracle is cheap.
"""

import numpy as np
import pandas as pd
import pytest

import volas
from volas import DataFrame

nan = float("nan")


def _s(values):
    return DataFrame({"a": list(values)})["a"]


# --- shape ------------------------------------------------------------------

def test_shape_is_one_tuple():
    assert _s([1.0, 2.0, 3.0]).shape == (3,)
    assert _s([]).shape == (0,)


# --- fillna / ffill / bfill -------------------------------------------------

def test_fillna_value():
    np.testing.assert_array_equal(_s([3.0, volas.NA, 1.0]).fillna(0.0).to_numpy(), [3, 0, 1])


def test_ffill():
    src = [volas.NA, 3.0, volas.NA, volas.NA, 1.0]
    np.testing.assert_array_equal(_s(src).ffill().to_numpy(), [nan, 3, 3, 3, 1])
    out = _s([1.0, nan, volas.NA, 3.0]).ffill()
    assert out.notna().to_list() == [True] * 4
    assert out.isnan().to_list() == [False, True, True, False]


def test_bfill():
    src = [3.0, volas.NA, volas.NA, 1.0, volas.NA]
    np.testing.assert_array_equal(_s(src).bfill().to_numpy(), [3, 1, 1, 1, nan])
    out = _s([1.0, nan, volas.NA, 3.0]).bfill()
    assert out.notna().to_list() == [True] * 4
    assert out.isnan().to_list() == [False, True, False, False]
    assert out.iloc[2] == 3.0


def test_fillna_requires_a_value():
    # pandas 3.0 removed fillna(method=); fillna now needs a value
    with pytest.raises(TypeError):
        _s([nan]).fillna()


def test_fillna_on_non_float_column_is_passthrough():
    mask = _s([1.0, 2.0]) > 1.5  # a bool Series
    np.testing.assert_array_equal(mask.fillna(False).to_numpy(), mask.to_numpy())
    with pytest.raises(volas.DTypeError):
        mask.fillna(0.0)


# --- astype -----------------------------------------------------------------

def test_astype_numeric():
    assert _s([1.0, 2.0]).astype("int64").dtype == "int64"
    assert _s([1.0, 0.0]).astype("bool").dtype == "bool"


def test_astype_int_with_non_finite_raises():
    with pytest.raises(ValueError, match="NaN"):
        _s([1.0, nan, 3.0]).astype("int64")
    with pytest.raises(OverflowError, match="int64"):
        _s([1.0, float("inf"), 3.0]).astype("int64")
    assert _s([1.0, volas.NA, 3.0]).astype("int64").to_list() == [1, volas.NA, 3]


def test_astype_string_to_datetime():
    out = DataFrame({"a": ["2020-01-01", "2020-01-02"]})["a"].astype("datetime64[ns]")
    assert out.dtype == "datetime64[ns]"


def test_astype_datetime_to_datetime_roundtrips():
    dt = volas.to_datetime(DataFrame({"a": ["2020-01-01"]})["a"])
    assert dt.astype("datetime64[ns]").dtype == "datetime64[ns]"


def test_astype_epoch_int_to_datetime():
    out = DataFrame({"a": [1_577_836_800]})["a"].astype("datetime64[s]")
    assert out.dtype == "datetime64[ns]"


# --- cumsum / round / abs / clip --------------------------------------------

def test_cumsum_keeps_na_and_respects_nan_policy():
    assert _s([1.0, volas.NA, 2.0, 3.0]).cumsum().to_list() == [1.0, volas.NA, 3.0, 6.0]
    source = _s([1.0, nan, 3.0])
    propagated = source.cumsum()
    assert propagated.notna().to_list() == [True, True, True]
    assert propagated.isnan().to_list() == [False, True, True]
    assert source.cumsum(nan_policy="omit").to_list() == [1.0, volas.NA, 4.0]


@pytest.mark.parametrize("op,first,second,third,last", [
    ("cummax", 1.0, 2.0, 4.0, 4.0),
    ("cummin", 3.0, 1.0, 2.0, 1.0),
    ("cumprod", 1.0, 2.0, 4.0, 8.0),
])
def test_other_cumulative_reductions_keep_na_and_respect_nan_policy(op, first, second, third, last):
    expected = [first, volas.NA, second, last]
    assert getattr(_s([first, volas.NA, second, third]), op)().to_list() == expected
    method = getattr(_s([first, nan, second, third]), op)
    assert method(nan_policy="omit").to_list() == expected
    assert method().isnan().to_list() == [False, True, True, True]
    assert method().notna().to_list() == [True] * 4


def test_prod_skips_na_and_empty_identity_requires_zero_minimum():
    assert _s([1.0, volas.NA, 2.0, 3.0]).prod() == 6.0
    assert np.isnan(_s([nan, nan]).prod())
    for source in (_s([volas.NA, volas.NA]), _s([])):
        assert source.prod() is volas.NA
        assert source.prod(min_count=0) == 1.0


def test_sem_skew_kurt_match_pandas():
    s = _s([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])  # values cross-checked vs pandas 3.0
    assert abs(s.sem() - 0.7559289460184544) < 1e-9
    assert abs(s.skew() - 0.8184875533567997) < 1e-9
    assert abs(s.kurt() - 0.9406250000000004) < 1e-9
    assert _s([1.0]).sem() is volas.NA
    assert _s([1.0, 2.0]).skew() is volas.NA
    assert _s([1.0, 2.0, 3.0]).kurt() is volas.NA


def test_rank_methods_and_pct():
    src = [3.0, 1.0, 1.0, 2.0, nan]
    np.testing.assert_array_equal(_s(src).rank().to_numpy(), [4, 1.5, 1.5, 3, nan])
    np.testing.assert_array_equal(_s(src).rank(method="min").to_numpy(), [4, 1, 1, 3, nan])
    np.testing.assert_array_equal(_s(src).rank(method="dense").to_numpy(), [3, 1, 1, 2, nan])
    np.testing.assert_array_equal(_s(src).rank(ascending=False).to_numpy(), [1, 3.5, 3.5, 2, nan])
    np.testing.assert_array_equal(_s(src).rank(pct=True).to_numpy(), [1.0, 0.375, 0.375, 0.75, nan])
    series = _s([3.0, volas.NA, nan, 1.0])
    rank = series.rank()
    assert rank.iloc[0] == 2 and rank.iloc[1] is volas.NA and rank.iloc[3] == 1
    assert rank.notna().to_list() == [True, False, True, True]
    assert rank.isnan().to_list() == [False, False, True, False]
    with pytest.raises(TypeError):
        series.rank(na_option="keep")


def test_rank_unknown_method_raises():
    with pytest.raises(ValueError):
        _s([1.0, 2.0]).rank(method="bogus")


def test_describe_index_and_values():
    d = _s([1.0, 2.0, volas.NA, 4.0, 5.0]).describe()
    assert list(np.asarray(d.index)) == ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    np.testing.assert_allclose(
        np.asarray(d.to_numpy(), float),
        [4.0, 3.0, 1.8257418583505538, 1.0, 1.75, 3.0, 4.25, 5.0],
    )
    assert _s([3.0, volas.NA, nan, 1.0]).describe().iloc[0] == 3.0


def test_corr_cov_positional_pairwise():
    a = _s([1.0, 2.0, 3.0, 4.0])
    b = _s([1.0, 2.0, 3.0, 5.0])
    assert abs(a.corr(b) - 0.9827076298239906) < 1e-9
    assert abs(a.cov(b) - 2.1666666666666665) < 1e-9
    right = _s([1.0, 5.0, 3.0])
    assert abs(_s([1.0, volas.NA, 3.0]).corr(right) - 1.0) < 1e-9
    left = _s([1.0, nan, 3.0])
    assert np.isnan(left.corr(right)) and np.isnan(left.cov(right))
    assert abs(left.corr(right, nan_policy="omit") - 1.0) < 1e-9
    assert left.cov(right, nan_policy="omit") == 2.0
    for reduce in (left.corr, left.cov):
        with pytest.raises(ValueError, match="NaN"):
            reduce(right, nan_policy="raise")


def test_round_default_and_decimals_and_negative():
    np.testing.assert_array_equal(_s([1.4, 1.6]).round().to_numpy(), [1, 2])
    np.testing.assert_array_equal(_s([1.234, 2.567]).round(1).to_numpy(), [1.2, 2.6])
    np.testing.assert_array_equal(_s([14.0, 25.0]).round(-1).to_numpy(), [10, 20])  # 25 -> 20 (banker's)


def test_round_is_banker_half_to_even():
    # round-half-to-even (banker's), matching pandas / NumPy — ties go to the even neighbour
    np.testing.assert_array_equal(_s([0.5, 1.5, 2.5, 3.5]).round(0).to_numpy(), [0, 2, 2, 4])


def test_abs():
    np.testing.assert_array_equal(_s([-1.0, 2.0, -3.0]).abs().to_numpy(), [1, 2, 3])


def test_clip_bounds_and_nan_preserved():
    np.testing.assert_array_equal(_s([-1.0, 1.0, 3.0]).clip(0.0, 2.0).to_numpy(), [0, 1, 2])
    np.testing.assert_array_equal(_s([-1.0, 5.0]).clip(lower=0.0).to_numpy(), [0, 5])
    np.testing.assert_array_equal(_s([-1.0, 5.0]).clip(upper=2.0).to_numpy(), [-1, 2])
    np.testing.assert_array_equal(_s([nan, 5.0]).clip(0.0, 1.0).to_numpy(), [nan, 1])
    np.testing.assert_array_equal(_s([1.0, 5.0]).clip().to_numpy(), [1, 5])  # no-op


# --- quantile ---------------------------------------------------------------

@pytest.mark.parametrize("q", [0.0, 0.25, 0.5, 0.75, 1.0, 0.3])
def test_quantile_matches_pandas_linear(q):
    data = [5.0, 1.0, 4.0, 2.0, 3.0]
    assert _s(data).quantile(q) == pytest.approx(pd.Series(data).quantile(q))


def test_quantile_skips_na():
    assert _s([1.0, volas.NA, 3.0]).quantile(0.5) == 2.0


def test_quantile_empty_is_na():
    assert _s([volas.NA, volas.NA]).quantile(0.5) is volas.NA


def test_quantile_out_of_range_raises():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        _s([1.0]).quantile(1.5)


# --- idxmax / idxmin --------------------------------------------------------

def test_idxmax_idxmin_rangeindex():
    assert _s([3.0, 1.0, 5.0, 2.0]).idxmax() == 2
    assert _s([3.0, 1.0, 5.0, 2.0]).idxmin() == 1


def test_idxmax_skips_na_and_takes_first_max():
    assert _s([volas.NA, 5.0, 5.0, 1.0]).idxmax() == 1
    assert _s([nan, 5.0, 5.0, 1.0]).idxmax() is volas.NA


def test_idxmax_returns_datetime_label():
    # On a DatetimeIndex the label is a volas.Timestamp, like ``Row.name`` —
    # never a bare string or np.datetime64; it equals the parsed instant.
    d = DataFrame({"v": [1.0, 9.0, 3.0], "t": ["2020-01-01", "2020-01-02", "2020-01-03"]})
    d["t"] = volas.to_datetime(d["t"])
    d = d.set_index("t")
    label = d["v"].idxmax()
    assert isinstance(label, volas.Timestamp)
    assert label == volas.Timestamp("2020-01-02 00:00:00")
    assert (label == "2020-01-02 00:00:00") is False   # a string is not an instant (pandas)


def test_idxmax_and_idxmin_all_missing():
    for source in (_s([nan, nan]), _s([volas.NA, volas.NA])):
        assert source.idxmax() is volas.NA
        assert source.idxmin() is volas.NA
