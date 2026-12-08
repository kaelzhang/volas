"""Boolean conversion carries validity.

A missing value (float NaN, int / bool NA) never becomes a present ``True`` /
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


@pytest.mark.parametrize("missing", [nan, None, NA])
def test_logical_with_a_missing_scalar_is_kleene(missing):
    s = _s([True, False])
    assert (s & missing).to_list() == [NA, False]
    assert (s | missing).to_list() == [True, NA]
    assert (s ^ missing).to_list() == [NA, NA]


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
    import volas_rs

    masked = volas_rs._unpickle({
        "format": 5,
        "type": "Series",
        "name": "a",
        "column": ("int64", np.array([7, 0], dtype=np.int64), np.array([False, True])),
        "index": {"kind": "range", "name": None, "start": 0, "len": 2},
    })
    inverted = ~masked
    assert inverted.dtype == "int64"
    assert inverted.to_list() == [NA, -1]


def test_bool_of_a_missing_single_value_raises():
    with pytest.raises(TypeError, match="NA is ambiguous"):
        bool(_s([nan]))
    with pytest.raises(TypeError, match="NA is ambiguous"):
        bool(_s([None, True]).iloc[0:1])
    with pytest.raises(TypeError, match=BITWISE_DTYPE_ERROR):
        bool(_s([1.0]))
    assert bool(_s([0])) is False


def test_any_all_read_validity_consistently():
    assert _s([nan, 0.0]).any() == False  # noqa: E712 — a missing cell is skipped
    assert _s([nan, 1.0]).all() == True  # noqa: E712
    df = volas.DataFrame({"f": [nan, 0.0], "s": ["", "x"], "i": [None, 2]})
    assert df.any().index.tolist() == ["f", "i"]  # str is not truth-valued, like Series.any
    assert df.any().to_list() == [False, True]
    assert df.all().to_list() == [False, True]
    with pytest.raises(TypeError):
        df["s"].any()

