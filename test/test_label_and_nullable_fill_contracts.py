"""Cross-entry-point regressions for row labels, column names and nullable fills."""

from __future__ import annotations

import numpy as np
import pytest

import volas


# where/mask requires the condition frame to share the source's column order.
def test_where_requires_column_alignment_in_order():
    prices = volas.DataFrame({"AAPL": [150.0, 152.0], "MSFT": [300.0, 305.0]})
    signal = volas.DataFrame({"MSFT": [True, False], "AAPL": [False, True]})
    with pytest.raises(ValueError):
        prices.where(signal)
    result = prices.where(signal[["AAPL", "MSFT"]])
    assert result.columns == ["AAPL", "MSFT"]
    np.testing.assert_array_equal(result.index, prices.index)
    assert result["AAPL"].to_list() == [volas.NA, 152.0]
    assert result["MSFT"].to_list() == [300.0, volas.NA]


def test_where_different_column_set_raises():
    prices = volas.DataFrame({"AAPL": [150.0, 152.0], "MSFT": [300.0, 305.0]})
    cond = volas.DataFrame({"AAPL": [True, False], "TSLA": [True, False]})
    with pytest.raises(ValueError):
        prices.where(cond)


# drop of a missing label raises KeyError (was a silent
# no-op). fail-loud.
def test_drop_missing_label_raises():
    df = volas.DataFrame({"a": [1.0], "b": [2.0]})
    with pytest.raises(KeyError):
        df.drop(["z"], axis=1)


# three entry points must not breach the unique-column
# contract — reset_index name collision and rename collision now raise.
def test_reset_index_name_collision_raises():
    df = volas.DataFrame({"index": [9.0], "a": [1.0]})   # 'index' collides with the reset name
    with pytest.raises((ValueError, KeyError)):
        df.reset_index()


def test_rename_collision_raises():
    df = volas.DataFrame({"a": [1.0], "b": [2.0]})
    with pytest.raises((ValueError, KeyError)):
        df.rename({"b": "a"})                            # b -> a collides with existing a


# DataFrame(data, index=...) attaches explicit row labels at
# construction (same kinds + uniqueness rules as set_index).
def test_dataframe_index_kwarg():
    df = volas.DataFrame({"a": [1.0, 2.0]}, index=[10, 20])
    assert df.reset_index().iloc[:, 0].to_list() == [10, 20]


# a non-binary numeric fill into a bool column raises
# (the bool dtype is preserved) — was a silent promotion to float64.
def test_bool_fillna_non_binary_raises():
    s = volas.DataFrame({"x": [True, None, False]})["x"]
    with pytest.raises((TypeError, ValueError)):
        s.fillna(2)


# fillna accepts pd.NA like np.nan / volas.NA — the NA synonyms
# are uniform at the boundary.
def test_fillna_pd_na_accepted():
    import pandas as pd
    s = volas.DataFrame({"x": [1.0, None]})["x"]
    assert s.fillna(pd.NA).isna().to_list() == [False, True]   # NA fill -> identity
