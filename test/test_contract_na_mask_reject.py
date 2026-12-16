"""Read masks select known true rows. Assignment rejects unknown conditions."""

import pytest
import volas
from volas import DataFrame

NA = volas.NA


def _na_mask():
    return DataFrame({"m": [True, NA, False]})["m"]


def _na_cond_frame():
    return DataFrame({"x": [True, NA, False]})


def _s():
    return DataFrame({"x": [1, 2, 3]})["x"]


def _df():
    return DataFrame({"x": [10, 20, 30]})


def test_series_getitem_with_unknown_condition():
    assert _s()[_na_mask()].to_list() == [1]
    assert _s()[~_na_mask()].to_list() == [3]


def test_dataframe_getitem_with_unknown_condition():
    assert _df()[_na_mask()]["x"].to_list() == [10]
    assert _df()[~_na_mask()]["x"].to_list() == [30]


def test_series_where_with_unknown_condition():
    assert _s().where(_na_mask(), 0).to_list() == [1, NA, 0]


def test_series_mask_with_unknown_condition():
    assert _s().mask(_na_mask(), 0).to_list() == [0, NA, 3]


def test_dataframe_where_with_unknown_condition():
    assert _df().where(_na_cond_frame(), 0)["x"].to_list() == [10, NA, 0]


def test_dataframe_mask_with_unknown_condition():
    assert _df().mask(_na_cond_frame(), 0)["x"].to_list() == [0, NA, 30]


def test_row_mask_assignment_na_rejected():
    df = _df()
    with pytest.raises(ValueError):
        df[_na_mask()] = 0
    assert df["x"].to_list() == [10, 20, 30]


def test_cell_mask_assignment_na_rejected():
    df = _df()
    with pytest.raises(ValueError):
        df[_na_cond_frame()] = 0
    assert df["x"].to_list() == [10, 20, 30]


def test_dataframe_iloc_keeps_only_known_true_rows():
    assert _df().iloc[_na_mask()]["x"].to_list() == [10]
    assert _df().iloc[~_na_mask()]["x"].to_list() == [30]


# --- a dense (no-NA) bool mask is unaffected --------------------------------

def test_dense_bool_mask_still_works():
    s, df = _s(), _df()
    good = DataFrame({"m": [True, False, True]})["m"]
    good_f = DataFrame({"x": [True, False, True]})
    assert s[good].to_list() == [1, 3]
    assert df[good].shape == (2, 1)
    assert s.where(good, 0).to_list() == [1, 0, 3]
    assert df.where(good_f, 0)["x"].to_list() == [10, 0, 30]
