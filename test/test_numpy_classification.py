"""A NumPy array is classified by what it is — its rank, dtype and shape as NumPy holds
them — never by an attribute a subclass can override: an `ndarray` subclass whose
`ndim` says 0 (or raises) is still a one-element array, refused where a plain one is,
never broadcast over a column as a scalar; a `Timestamp` compares one as its base
`ndarray`. An attribute another object raises propagates instead of meaning "no array".
"""

import operator
import warnings

import numpy as np
import pytest

from volas import DataFrame, Timestamp


class HiddenDim(np.ndarray):
    @property
    def ndim(self):
        return 0


class BrokenDim(np.ndarray):
    @property
    def ndim(self):
        raise RuntimeError("dimension lookup failed")


def frame():
    return DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})


def cached_frame():
    df = DataFrame({"close": [1.0, 2.0]})
    df["ma:1"]
    return df


# every entry that writes, fills, appends, compares or computes with a value
ENTRIES = {
    "column": lambda df, v: df.__setitem__("x", v),
    "cached-column": lambda df, v: df.__setitem__("ma:1", v),
    "loc-column": lambda df, v: df.loc.__setitem__((slice(None), "x"), v),
    "iloc-column": lambda df, v: df.iloc.__setitem__((slice(None), 0), v),
    "loc-columns": lambda df, v: df.loc.__setitem__((slice(None), ["x", "y"]), v),
    "iloc-columns": lambda df, v: df.iloc.__setitem__((slice(None), [0, 1]), v),
    "iloc-mask-columns": lambda df, v: df.iloc.__setitem__((slice(None), [True, True]), v),
    "loc-cell": lambda df, v: df.loc.__setitem__((0, "x"), v),
    "iloc-cell": lambda df, v: df.iloc.__setitem__((0, 0), v),
    "at": lambda df, v: df.at.__setitem__((0, "x"), v),
    "iat": lambda df, v: df.iat.__setitem__((0, 0), v),
    "row-mask": lambda df, v: df.loc.__setitem__(([True, False], "x"), v),
    "cell-mask": lambda df, v: df.__setitem__(df > 1.5, v),
    "dict-append": lambda df, v: df.append({"x": v, "y": 0.0}),
    "series-cell": lambda df, v: df["x"].__setitem__(0, v),
    "series-mask": lambda df, v: df["x"].__setitem__([True, False], v),
    "series-fillna": lambda df, v: df["x"].fillna(v),
    "series-where": lambda df, v: df["x"].where(df["x"] > 1.5, v),
    "series-mask-fill": lambda df, v: df["x"].mask(df["x"] > 1.5, v),
    "frame-fillna": lambda df, v: df.fillna(v),
    "frame-where": lambda df, v: df.where(df > 1.5, v),
    "frame-mask": lambda df, v: df.mask(df > 1.5, v),
    "series-add": lambda df, v: df["x"] + v,
    "series-compare": lambda df, v: df["x"] == v,
    "series-logic": lambda df, v: (df["x"] > 1.5) & v.astype(bool),
    "frame-compare": lambda df, v: df == v,
    "series-replace-match": lambda df, v: df["x"].replace(v, 0.0),
    "series-replace-value": lambda df, v: df["x"].replace(1.0, v),
    "frame-replace": lambda df, v: df.replace(v, 0.0),
}


def state(df):
    return {name: df[name].to_list() for name in df.columns}


def outcome(entry, cls):
    df = cached_frame() if entry == "cached-column" else frame()
    value = np.array([5.0]).view(cls)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            result = ENTRIES[entry](df, value)
        except Exception as error:  # noqa: BLE001 - the outcome is compared
            # an error naming the value's type names the subclass: compare it as the base
            answer = f"{type(error).__name__}: {error}".replace(cls.__name__, "ndarray")
        else:
            answer = repr(state(result) if hasattr(result, "columns") else result.to_list() if hasattr(result, "to_list") else result)
    return answer, state(df)


@pytest.mark.parametrize("cls", [HiddenDim, BrokenDim])
@pytest.mark.parametrize("entry", ENTRIES)
def test_an_array_subclass_is_written_as_the_array_it_is(entry, cls):
    assert outcome(entry, cls) == outcome(entry, np.ndarray)


def test_a_one_element_array_is_never_broadcast_over_a_column():
    # what the subclasses claim, which volas never asks
    assert np.array([5.0]).view(HiddenDim).ndim == 0
    with pytest.raises(RuntimeError, match="dimension lookup failed"):
        np.array([5.0]).view(BrokenDim).ndim  # noqa: B018 - the property raises
    for cls in (np.ndarray, HiddenDim, BrokenDim):
        df = frame()
        with pytest.raises(ValueError, match="has length 1 but frame height is 2"):
            df["x"] = np.array([5.0]).view(cls)
        assert df["x"].to_list() == [1.0, 2.0]
    df = frame()
    df["x"] = np.array(5.0)  # a 0-d array is one value
    assert df["x"].to_list() == [5.0, 5.0]


class RaisingDim:
    @property
    def ndim(self):
        raise RuntimeError("dimension lookup failed")


class RaisingDtype:
    ndim = 1

    @property
    def dtype(self):
        raise RuntimeError("dtype lookup failed")

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [1.0, 2.0][i]


@pytest.mark.parametrize("call", [
    lambda df: df.__setitem__("x", RaisingDim()),
    lambda df: df["x"] + RaisingDim(),
    lambda df: df.fillna(RaisingDim()),
    lambda df: df.__setitem__("x", RaisingDtype()),
    lambda df: df.iloc[RaisingDtype()],
])
def test_an_attribute_error_of_another_object_propagates(call):
    df = frame()
    with pytest.raises(RuntimeError, match="lookup failed"):
        call(df)
    assert state(df) == state(frame())


class Ufunc(np.ndarray):
    def __array_ufunc__(self, *args, **kwargs):
        return "subclass answered"


class Kind(np.ndarray):
    dtype = property(lambda self: np.dtype("f8"))


class Shape(np.ndarray):
    shape = property(lambda self: (2, 1))


COMPARISONS = [operator.lt, operator.le, operator.eq, operator.ne, operator.gt, operator.ge]
REFLECTED = {operator.lt: operator.gt, operator.le: operator.ge, operator.eq: operator.eq,
             operator.ne: operator.ne, operator.gt: operator.lt, operator.ge: operator.le}


@pytest.mark.parametrize("cls", [np.matrix, Ufunc, Kind, Shape])
@pytest.mark.parametrize("dtype", ["M8[s]", "M8[ns]", "M8"])
@pytest.mark.parametrize("compare", COMPARISONS)
def test_a_timestamp_compares_an_array_subclass_as_its_base_ndarray(cls, dtype, compare):
    assert np.add(np.zeros(1).view(Ufunc), 1) == "subclass answered"  # the override is live
    ts = Timestamp("2020-01-01")
    cells = ["NaT", "NaT"] if dtype == "M8" else ["2020-01-01", "2021-01-01"]
    base = np.array([cells], dtype=dtype)
    if cls is not np.matrix:
        base = base[0]
    expected = compare(ts, base)
    assert type(expected) is np.ndarray
    for result in (compare(ts, base.view(cls)), REFLECTED[compare](base.view(cls), ts)):
        assert type(result) is np.ndarray
        assert result.shape == base.shape
        assert result.tolist() == expected.tolist()


def test_an_object_claiming_to_be_an_array_is_no_array():
    class Forged:
        __class__ = np.ndarray
        shape = (3,)
        dtype = np.dtype("f8")

    forged = Forged()
    assert isinstance(forged, np.ndarray)
    assert (Timestamp("2020-01-01") == forged) is False
    assert (Timestamp("2020-01-01") != forged) is True


class _KindedArrayLike:
    """A non-NumPy 1-D array-like whose `dtype` names only a kind character."""

    def __init__(self, values, kind):
        self.values = list(values)
        self.dtype = type("Dtype", (), {"kind": kind, "itemsize": 8})()
        self.ndim = 1
        self.shape = (len(self.values),)

    def __len__(self):
        return len(self.values)

    # Marks the object as a sequence; the column is read through `tolist()`, not this.
    __getitem__ = lambda self, position: self.values[position]  # noqa: E731

    def tolist(self):
        return list(self.values)


@pytest.mark.parametrize(("kind", "message"), [
    ("c", "complex values have no volas dtype"),
    ("m", "timedelta values have no volas dtype"),
])
def test_array_like_kind_without_a_volas_dtype_is_refused(kind, message):
    with pytest.raises(TypeError, match=message):
        DataFrame({"a": _KindedArrayLike([1.0, 2.0], kind)})


def test_array_like_of_an_unknown_kind_is_read_through_its_values():
    # "X" is no NumPy kind: the array-like's own values decide the column.
    assert DataFrame({"a": _KindedArrayLike([1.0, 2.0], "X")})["a"].to_list() == [1.0, 2.0]
