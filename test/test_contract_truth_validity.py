"""Boolean conversion carries validity.

A missing value never becomes a present ``True`` /
``False`` through truth conversion. Boolean bitwise ops follow Kleene logic,
``~NA`` is NA, ``bool()`` of a missing single value raises, and Series /
DataFrame ``any`` / ``all`` read validity-aware truth values.
"""

import pytest

import volas

NA = volas.NA
nan = float("nan")
BITWISE_DTYPE_ERROR = "^bitwise operands require boolean or integer dtype$"


def _s(values):
    return volas.DataFrame({"a": values})["a"]


@pytest.mark.parametrize("missing", [None, NA])
def test_logical_with_a_missing_scalar_is_kleene(missing):
    s = _s([True, False])
    assert (s & missing).to_list() == [NA, False]
    assert (s | missing).to_list() == [True, NA]
    assert (s ^ missing).to_list() == [NA, NA]


def test_float_nan_requires_explicit_boolean_conversion():
    for result in (lambda: _s([True]) & nan, lambda: _s([True]) | nan, lambda: _s([True]) ^ nan):
        with pytest.raises(TypeError, match=BITWISE_DTYPE_ERROR):
            result()


def test_logical_with_missing_numeric_cells_requires_explicit_conversion():
    b = _s([True, True, False])
    with pytest.raises(TypeError, match=BITWISE_DTYPE_ERROR):
        b & _s([nan, 1.0, nan])
    ints = _s([None, 0, None])
    with pytest.raises(TypeError, match="convert explicitly"):
        b | ints
    assert (b | ints.astype("bool")).to_list() == [True, True, NA]
    inverted = ~_s([None, 1])
    assert inverted.dtype == "int64"
    assert inverted.to_list() == [NA, -2]
    with pytest.raises(TypeError, match=BITWISE_DTYPE_ERROR):
        ~_s([nan, 0.0])
    # a payload under an Arrow-style NA slot is never read
    import numpy as np
    masked = _s(np.ma.array(np.array([7, 0], dtype=np.int64), mask=[True, False]))
    inverted = ~masked
    assert inverted.dtype == "int64"
    assert inverted.to_list() == [NA, -1]


def test_bool_of_a_missing_single_value_raises():
    for series in (_s([nan]), _s([None, True]).iloc[0:1], _s([1.0]), _s([0])):
        with pytest.raises(ValueError, match="ambiguous"):
            bool(series)
    with pytest.raises(TypeError, match="NA is ambiguous"):
        bool(_s([None, True]).iloc[0])
    assert bool(_s([0]).iloc[0]) is False
    assert bool(_s([nan]).iloc[0]) is True


def test_any_all_read_validity_consistently():
    assert not _s([None, 0.0]).any()
    assert _s([None, 1.0]).all()
    missing = _s([NA])
    assert not missing.any() and missing.all()
    valid_nan = _s([nan])
    assert valid_nan.any() and valid_nan.all()
    df = volas.DataFrame({"f": [None, 0.0], "s": ["", "x"], "i": [None, 2]})
    assert df.any().index.tolist() == ["f", "i"]  # str is not truth-valued, like Series.any
    assert df.any().to_list() == [False, True]
    assert df.all().to_list() == [False, True]
    with pytest.raises(TypeError):
        df["s"].any()

