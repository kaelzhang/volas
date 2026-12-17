"""Multidimensional frames and non-1-D array-likes are never unpacked as 1-D sequences.

Python's sequence protocol exposes any object with ``__getitem__`` as a sequence; for a
pandas or volas DataFrame, iteration yields its column headers. volas admits array-likes
(NumPy arrays, volas / pandas DataFrames, and objects exposing ``ndim``, ``shape`` or
``__array__``) as a column or sequence only when they are 1-D; every other rank is
refused with ``TypeError`` at the shared dimensionality and sequence admission owners.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import volas
import volas_rs
from volas import DataFrame


class _ArrayLike2DInt:
    """Non-ndarray 2-D container exposing ``ndim`` and integer ``dtype``."""

    ndim = 2
    dtype = np.dtype("int64")

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [0, 1][i]


class _ArrayLike2DFloat:
    """Non-ndarray 2-D container exposing ``ndim`` and float ``dtype``."""

    ndim = 2
    dtype = np.dtype("float64")

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [1.5, 2.5][i]


class _ArrayLike2DBool:
    """Non-ndarray 2-D container exposing ``ndim`` and bool ``dtype``."""

    ndim = 2
    dtype = np.dtype("bool")

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [True, False][i]


class _ArrayLike2DStr:
    """Non-ndarray 2-D container exposing ``ndim`` and unicode string ``dtype``."""

    ndim = 2
    dtype = np.dtype("U1")

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return ["a", "b"][i]


class _ArrayLike2DDatetime:
    """Non-ndarray 2-D container exposing ``ndim`` and datetime64 ``dtype``."""

    ndim = 2
    dtype = np.dtype("datetime64[ns]")

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return np.datetime64(["2024-01-01", "2024-01-02"][i], "ns")


class _ShapeOnly2D:
    """2-D container exposing only ``shape`` (no ``ndim`` or ``__array__``)."""

    shape = (2, 2)

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [0, 1][i]


class _ShapeOnly2DStr:
    """2-D string-yielding container exposing only ``shape``."""

    shape = (2, 2)

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return ["a", "b"][i]


class _ArrayProto2D:
    """2-D container exposing only ``__array__`` (no ``ndim`` or ``shape``)."""

    def __array__(self, dtype=None, copy=None):
        return np.zeros((2, 2), dtype=dtype or np.int64)

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [0, 1][i]


class _ArrayProto2DStr:
    """2-D string-yielding container exposing only ``__array__``."""

    def __array__(self, dtype=None, copy=None):
        return np.array([["a", "b"], ["c", "d"]])

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return ["a", "b"][i]


class _ShapeOnly0D:
    """0-D container exposing only ``shape = ()`` and ``__getitem__``."""

    shape = ()

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [0, 1][i]


class _ArrayProto0D:
    """0-D container exposing only ``__array__`` returning a 0-D array."""

    def __array__(self, dtype=None, copy=None):
        return np.array(5.0)

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [0, 1][i]


class _ShapeOnly1D:
    """Valid 1-D sequence exposing ``shape = (2,)``."""

    shape = (2,)

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [10.0, 20.0][i]


class _ArrayProto1D:
    """Valid 1-D sequence exposing ``__array__`` returning a 1-D array."""

    def __array__(self, dtype=None, copy=None):
        return np.array([10.0, 20.0])

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [10.0, 20.0][i]


class _BadBoolNdim:
    """Malformed array-like whose ``ndim`` is a ``bool``."""

    ndim = True

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [1.0, 2.0][i]


class _BadArrayProtoReturn:
    """Malformed array-like whose ``__array__`` returns a non-ndarray."""

    def __array__(self, dtype=None, copy=None):
        return self

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return [1.0, 2.0][i]


def _vdf():
    return DataFrame({"a": [10.0, 20.0], "b": [30.0, 40.0]})


def _vdf_str():
    return DataFrame({"s": ["a", "b"]})


def _vdf_bool():
    return DataFrame({"p": [True, True]})


def _vdf_dt():
    return DataFrame({"2024-01-01": [1.0, 2.0], "2024-01-02": [3.0, 4.0]})


def _pdf_int():
    # Default RangeIndex column headers [0, 1] match row positions and numeric values.
    return pd.DataFrame([[100.0, 200.0], [300.0, 400.0]])


def _pdf_bool_all_false():
    # Every cell is False, but column headers are [True, False].
    return pd.DataFrame({True: [False, False], False: [False, False]})


def _pdf_str():
    return pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})


def _pdf_1x1():
    return pd.DataFrame([[100.0]])


def _pa_table():
    return pa.table({"a": [1, 2], "b": [3, 4]})


NON_1D_NUMERIC_LIKE = [
    pytest.param(_pdf_int, id="pandas-df-int-headers"),
    pytest.param(_vdf, id="volas-df"),
    pytest.param(_ArrayLike2DInt, id="ndim2-int64"),
    pytest.param(_ArrayLike2DFloat, id="ndim2-float64"),
    pytest.param(_ArrayLike2DBool, id="ndim2-bool"),
    pytest.param(_ArrayLike2DStr, id="ndim2-str"),
    pytest.param(_ArrayLike2DDatetime, id="ndim2-datetime"),
    pytest.param(_ShapeOnly2D, id="shape-2d"),
    pytest.param(_ArrayProto2D, id="array-proto-2d"),
    pytest.param(_pa_table, id="pyarrow-table"),
    pytest.param(lambda: np.zeros((2, 2), dtype=np.int64), id="ndarray-2d-int"),
]

NON_1D_HEADER_CONTAINERS = [
    pytest.param(_vdf, id="volas-df"),
    pytest.param(_pdf_str, id="pandas-df-str-headers"),
    pytest.param(_ArrayLike2DStr, id="ndim2-str"),
    pytest.param(_ShapeOnly2DStr, id="shape-2d-str"),
    pytest.param(_ArrayProto2DStr, id="array-proto-2d-str"),
]


def test_series_arithmetic_comparison_logic_and_between_reject_2d_frames_and_array_likes():
    s = _vdf()["a"]
    s_str = _vdf_str()["s"]
    s_bool = _vdf_bool()["p"]
    s1 = DataFrame({"close": [100.0]})["close"]

    for factory in (_pdf_int, _vdf, _ArrayLike2DInt, _ShapeOnly2D, _ArrayProto2D):
        other = factory()
        with pytest.raises(TypeError):
            _ = s + other
        with pytest.raises(TypeError):
            _ = s * other
        with pytest.raises(TypeError):
            _ = s == other
        with pytest.raises(TypeError):
            s.between(other, other)

    with pytest.raises(TypeError):
        _ = s_str == _pdf_str()
    with pytest.raises(TypeError):
        _ = s_bool & _pdf_bool_all_false()
    with pytest.raises(TypeError):
        _ = s1 + _pdf_1x1()


@pytest.mark.parametrize("factory", NON_1D_NUMERIC_LIKE)
def test_construction_column_assignment_index_and_to_datetime_reject_non_1d(factory):
    bad = factory()
    with pytest.raises(TypeError):
        DataFrame({"x": bad})
    with pytest.raises(TypeError):
        DataFrame({"v": [10, 20]}, index=bad)
    with pytest.raises(TypeError):
        volas.to_datetime(bad, unit="s")

    df = _vdf()
    with pytest.raises(TypeError):
        df["x"] = bad
    with pytest.raises(TypeError):
        df.iloc[:, 0] = bad
    with pytest.raises(TypeError):
        df.loc[:, "a"] = bad
    assert df.columns == ["a", "b"]
    assert df["a"].to_list() == [10.0, 20.0]


def test_to_datetime_rejects_dataframe_with_date_headers():
    with pytest.raises(TypeError):
        volas.to_datetime(_vdf_dt())


def test_zero_dim_shape_and_array_proto_are_rejected_as_columns_and_sequences():
    for bad in (_ShapeOnly0D(), _ArrayProto0D()):
        with pytest.raises(TypeError):
            DataFrame({"x": bad})
        with pytest.raises(TypeError):
            _vdf().iloc[bad]
        with pytest.raises(TypeError):
            _vdf().drop(bad)


def test_malformed_ndim_and_array_protocol_raise_errors():
    with pytest.raises(TypeError):
        DataFrame({"x": _BadBoolNdim()})
    with pytest.raises(TypeError, match="__array__"):
        DataFrame({"x": _BadArrayProtoReturn()})


def test_valid_1d_shape_array_proto_and_pyarrow_array_remain_admitted():
    assert DataFrame({"x": _ShapeOnly1D()})["x"].to_list() == [10.0, 20.0]
    assert DataFrame({"x": _ArrayProto1D()})["x"].to_list() == [10.0, 20.0]
    assert DataFrame({"x": pa.array([1, 2])})["x"].to_list() == [1, 2]

    class _NonTupleShape:
        shape = "circle"

        def __len__(self):
            return 2

        def __getitem__(self, i):
            return [1.0, 2.0][i]

    class _NonIntTupleShape:
        shape = ("a", "b")

        def __len__(self):
            return 2

        def __getitem__(self, i):
            return [3.0, 4.0][i]

    class _DisabledArrayProto:
        __array__ = None

        def __len__(self):
            return 2

        def __getitem__(self, i):
            return [5.0, 6.0][i]

    assert DataFrame({"x": _NonTupleShape()})["x"].to_list() == [1.0, 2.0]
    assert DataFrame({"x": _NonIntTupleShape()})["x"].to_list() == [3.0, 4.0]
    assert DataFrame({"x": _DisabledArrayProto()})["x"].to_list() == [5.0, 6.0]


def test_selectors_and_boolean_masks_reject_2d_dataframes_and_array_likes():
    pdf_int = _pdf_int()
    pdf_bool = _pdf_bool_all_false()
    pdf_str = _pdf_str()

    for bad in (pdf_int, pdf_bool, pdf_str, _vdf(), _ArrayLike2DInt(), _ShapeOnly2D(), _ArrayProto2D()):
        df = _vdf()
        s = df["a"]
        with pytest.raises(TypeError):
            _ = df[bad]
        with pytest.raises(TypeError):
            _ = df.iloc[bad]
        with pytest.raises(TypeError):
            _ = df.iloc[:, bad]
        with pytest.raises(TypeError):
            _ = df.loc[bad]
        with pytest.raises(TypeError):
            _ = df.loc[:, bad]
        with pytest.raises(TypeError):
            _ = s[bad]
        with pytest.raises(TypeError):
            _ = s.loc[bad]
        with pytest.raises(TypeError):
            df.iloc[bad, 0] = 99.0
        with pytest.raises(TypeError):
            df.iloc[0, bad] = 99.0
        with pytest.raises(TypeError):
            df.loc[bad, "a"] = 99.0
        with pytest.raises(TypeError):
            df.loc[0, bad] = 99.0
        with pytest.raises(TypeError):
            s[bad] = 99.0
        assert df["a"].to_list() == [10.0, 20.0]
        assert df["b"].to_list() == [30.0, 40.0]
        assert s.to_list() == [10.0, 20.0]

    # A pandas boolean DataFrame (even with all cells False) must never overwrite rows.
    df = _vdf()
    with pytest.raises(TypeError):
        df[pdf_bool] = 99.0
    assert df["a"].to_list() == [10.0, 20.0]
    assert df["b"].to_list() == [30.0, 40.0]

    # A volas boolean DataFrame remains a valid 2-D cell mask for df[mask] = value.
    cell_mask = DataFrame({"a": [True, False], "b": [False, True]})
    df[cell_mask] = 99.0
    assert df["a"].to_list() == [99.0, 20.0]
    assert df["b"].to_list() == [30.0, 99.0]


@pytest.mark.parametrize("factory", NON_1D_HEADER_CONTAINERS)
def test_drop_isin_io_export_and_constructor_options_reject_2d_containers(tmp_path, factory):
    bad = factory()
    df = _vdf()
    with pytest.raises(TypeError):
        df.drop(_pdf_int())
    with pytest.raises(TypeError):
        df.drop(bad, axis=1)
    with pytest.raises(TypeError):
        _vdf_str().isin(bad)
    with pytest.raises(TypeError):
        _vdf_str()["s"].isin(bad)
    with pytest.raises(TypeError):
        df.to_csv(columns=bad)
    with pytest.raises(TypeError):
        df.to_string(columns=bad)
    with pytest.raises(TypeError):
        df.fill_into(np.empty((2, 2)), columns=bad)
    with pytest.raises(TypeError):
        DataFrame(df, columns=bad)
    with pytest.raises(TypeError):
        DataFrame(df, window=2, max_lookback=bad)
    with pytest.raises(TypeError):
        volas_rs._directive_facts("ma:2", columns=bad)

    csv_path = tmp_path / "mini.csv"
    csv_path.write_text("a,b\n2024-01-01,2024-01-02\n", encoding="utf-8")
    with pytest.raises(TypeError):
        volas.read_csv(csv_path, na_values=bad)
    with pytest.raises(TypeError):
        volas.read_csv(csv_path, parse_dates=bad)

    class _FakePandas:
        columns = bad

    with pytest.raises(TypeError):
        DataFrame.from_pandas(_FakePandas())


@pytest.mark.parametrize("factory", [_vdf, _pdf_str, _ArrayLike2DStr, _ShapeOnly2DStr, _ArrayProto2DStr])
def test_pickle_sequence_fields_reject_2d_containers(factory):
    bad = factory()
    empty_state = dict(DataFrame({}).__reduce_ex__(4)[1][0])
    with pytest.raises(TypeError):
        volas_rs._unpickle(dict(empty_state, columns=bad))

    row_state = dict(DataFrame({"a": [1.0]}).iloc[0].__reduce_ex__(4)[1][0])
    for field in ("names", "columns"):
        with pytest.raises(TypeError):
            volas_rs._unpickle(dict(row_state, **{field: bad}))

    str_frame = DataFrame({"s": ["x", "y"]}, index=["i", "j"])
    str_state = dict(str_frame.__reduce_ex__(4)[1][0])
    with pytest.raises(TypeError):
        volas_rs._unpickle(dict(str_state, index=dict(str_state["index"], labels=bad)))
    with pytest.raises(TypeError):
        volas_rs._unpickle(dict(str_state, columns=[("s", ("str", bad, None))]))
