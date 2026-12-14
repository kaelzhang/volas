"""Parameter handling across DataFrame, Series, and window operations.

Negative integers raise ValueError. Supported keyword arguments are checked
against their documented behavior and intentional pandas differences.
"""

from __future__ import annotations

import pytest

import volas

_s = lambda: volas.DataFrame({"x": [3.0, 1.0, 2.0, 2.0]})["x"]
_df = lambda: volas.DataFrame({"a": [1.0, 1.0, 2.0], "b": [9.0, 9.0, 1.0]})


# negative ints -> clean ValueError (the head(-1) OverflowError lesson)
@pytest.mark.parametrize("call", [
    lambda: _s().rolling(-1),
    lambda: _s().rolling(2, min_periods=-1),
    lambda: _s().expanding(-1),
    lambda: _s().nlargest(-1),
    lambda: _s().nsmallest(-1),
    lambda: _s().fillna(0.0, limit=-1),
    lambda: _df().rolling(-1),
    lambda: _df().expanding(-1),
    lambda: _df().nlargest(-1, "a"),
    lambda: _df().nsmallest(-1, "a"),
    lambda: _df().fillna(0.0, limit=-1),
], ids=["s.rolling", "s.min_periods", "s.expanding", "s.nlargest", "s.nsmallest",
        "s.fillna_limit", "df.rolling", "df.expanding", "df.nlargest",
        "df.nsmallest", "df.fillna_limit"])
def test_negative_int_params_raise_valueerror(call):
    with pytest.raises(ValueError):
        call()


# between(inclusive=)
def test_between_inclusive():
    s = volas.DataFrame({"x": [1.0, 2.0, 3.0]})["x"]
    assert s.between(1, 3).to_list() == [True, True, True]            # both
    assert s.between(1, 3, inclusive="left").to_list() == [True, True, False]
    assert s.between(1, 3, inclusive="right").to_list() == [False, True, True]
    assert s.between(1, 3, inclusive="neither").to_list() == [False, True, False]
    with pytest.raises(ValueError):
        s.between(1, 3, inclusive="middle")


# drop_duplicates/duplicated keep=
def test_keep_last():
    s = volas.DataFrame({"x": [1.0, 2.0, 1.0]})["x"]
    assert s.duplicated(keep="first").to_list() == [False, False, True]
    assert s.duplicated(keep="last").to_list() == [True, False, False]
    assert s.drop_duplicates(keep="last").to_list() == [2.0, 1.0]
    df = _df()
    assert df.duplicated(keep="last").to_list() == [True, False, False]
    assert df.drop_duplicates(keep="last").shape == (2, 2)
    with pytest.raises(ValueError):
        s.duplicated(keep="middle")


# value_counts kwargs
def test_value_counts_kwargs():
    s = volas.DataFrame({"x": ["a", "b", "a", "a"]})["x"]
    norm = s.value_counts(normalize=True)
    assert norm.loc["a"] == pytest.approx(0.75)
    asc = s.value_counts(ascending=True)
    assert asc.to_list() == [1, 3]                       # least frequent first
    # dropna=False: a volas index has no missing-label slot -> clean error,
    # never a silent drop (documented divergence; use isna().sum()).
    assert s.value_counts(dropna=False).equals(s.value_counts())
    missing = volas.DataFrame({"x": [*s.to_list(), volas.NA]})["x"]
    with pytest.raises(ValueError, match="missing-label slot"):
        missing.value_counts(dropna=False)


# DataFrame and Series parameter parity: rank and fillna limit
def test_frame_kwarg_symmetry():
    df = volas.DataFrame({"a": [3.0, None, 1.0]})
    with pytest.raises(TypeError, match="na_option"):
        df.rank(na_option="top")
    assert df.rank()["a"].to_list() == [2.0, volas.NA, 1.0]
    assert df.fillna(0.0, limit=0)["a"].isna().to_list() == [False, True, False]


# rolling(0) raises ValueError — pandas instead returns
# all-NaN, which silently produces a useless column. Documented divergence.
def test_rolling_zero_waiver():
    with pytest.raises(ValueError):
        _s().rolling(0)


# ewm now takes the full pandas decay
# quartet (exactly one of com/span/halflife/alpha) plus adjust / ignore_na /
# min_periods — the old span-only waiver is retired; full census in
# test_window_method_contracts.py.
def test_ewm_full_decay_quartet():
    import inspect
    assert set(inspect.signature(_s().ewm).parameters) == {
        "com", "span", "halflife", "alpha", "min_periods", "adjust", "ignore_na", "nan_policy"}
    with pytest.raises(ValueError, match="nan_policy"):
        _s().ewm(alpha=0.5, nan_policy="unknown")
