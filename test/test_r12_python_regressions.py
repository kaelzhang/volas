"""Python regression tests for bounded frames, pickle widening, isin, fillna, and interop."""

from collections import deque
import pickle

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import volas
from volas import DataFrame, DTypeError, NA, Timestamp, to_datetime


def _series(values, dtype=None):
    return DataFrame({"v": values}, dtype=dtype)["v"]


# --- repr / to_string truncated 0-width and 1-width data columns -------------


def test_truncated_frame_zero_and_one_width_columns():
    # 0-width values (empty strings) and 1-width values ("a") with header=False
    # and with empty column header "" previously panicked in debug builds and
    # under-budgeted/misaligned ellipsis ("..") in release builds.
    n = 100
    df_empty = DataFrame({"": [""] * n, "a": ["x"] * n})
    rendered_repr = repr(df_empty)
    assert ".." in rendered_repr
    rendered_no_header = df_empty.to_string(max_rows=6, header=False)
    assert ".." in rendered_no_header
    lines = rendered_no_header.splitlines()
    # Every body/ellipsis row has consistent visual width (no jagged ellipsis line)
    row_lengths = {len(line) for line in lines}
    assert len(row_lengths) == 1

    rendered_no_index = df_empty.to_string(max_rows=6, header=False, index=False)
    assert ".." in rendered_no_index
    no_idx_lengths = {len(line) for line in rendered_no_index.splitlines()}
    assert len(no_idx_lengths) == 1


# --- pickle round-trip of bounded/compacted frames after widening ------------


def test_pickle_bounded_compacted_frame_after_lossless_widening():
    # Build a bounded frame with int64 close and declared ema:3, append enough
    # rows to trigger head compaction (origin > 0), then losslessly widen
    # close from int64 -> float64 on the visible window.
    w = DataFrame(
        {"close": np.arange(1, 21, dtype=np.int64)},
        window=3,
        max_lookback=["ema:3"],
    )
    w.append(DataFrame({"close": np.arange(21, 41, dtype=np.int64)}))
    assert w._physical_height < 40

    # Lossless widening on visible rows leaves ema:3 stale_by_write with a valid
    # protected hidden prefix and checkpoint under the original binding key.
    w["close"] = np.array([100.5, 101.5, 102.5], dtype=np.float64)

    copied = w.copy()
    restored = pickle.loads(pickle.dumps(w))

    assert restored.dtypes == copied.dtypes
    assert restored["close"].to_list() == copied["close"].to_list()
    # Both copy() and pickle round-trip preserve the stale-by-write state identically.
    with pytest.raises(ValueError, match="cannot recompute 'ema:3' exactly"):
        copied["ema:3"]
    with pytest.raises(ValueError, match="cannot recompute 'ema:3' exactly"):
        restored["ema:3"]


# --- isin typed empty/all-NA probes, deque/object ndarray, DTypeError --------


def test_isin_rejects_typed_empty_and_all_na_f64_probes():
    s_str = _series(["a", None])
    s_dt = to_datetime(["2024-01-01", None])
    df_str = DataFrame({"s": ["a", None]})
    df_dt = DataFrame({"t": s_dt})

    typed_f64_probes = [
        _series([], dtype="float64"),
        _series([None], dtype="float64"),
        np.array([], dtype=np.float64),
        np.ma.masked_array([1.0], mask=[True], dtype=np.float64),
    ]
    for probe in typed_f64_probes:
        with pytest.raises(DTypeError):
            s_str.isin(probe)
        with pytest.raises(DTypeError):
            s_dt.isin(probe)
        with pytest.raises(DTypeError):
            df_str.isin(probe)
        with pytest.raises(DTypeError):
            df_dt.isin(probe)

    # Untyped empty and all-NA sequences continue to work on every dtype
    assert s_str.isin([]).to_list() == [False, False]
    assert s_str.isin(deque()).to_list() == [False, False]
    assert s_str.isin([NA]).to_list() == [False, True]
    assert s_dt.isin(np.array([None], dtype=object)).to_list() == [False, True]


def test_isin_datetime_accepts_deque_and_object_ndarray():
    s = to_datetime(["2024-01-01 00:00:00", "2024-01-02 00:00:00", None])
    df = DataFrame({"t": s})

    mixed_deque = deque(["2024-01-01 00:00:00", Timestamp("2024-01-02 00:00:00")])
    assert s.isin(mixed_deque).to_list() == [True, True, False]
    assert df.isin(mixed_deque)["t"].to_list() == [True, True, False]

    mixed_obj = np.array(["2024-01-01 00:00:00", pd.NaT], dtype=object)
    assert s.isin(mixed_obj).to_list() == [True, False, True]
    assert df.isin(mixed_obj)["t"].to_list() == [True, False, True]


def test_isin_mixed_list_raises_dtype_error():
    s = _series([1, 2, 3])
    with pytest.raises(DTypeError):
        s.isin([1, "a"])
    with pytest.raises(DTypeError):
        DataFrame({"x": [1, 2, 3]}).isin([1, "a"])


# --- bool column filled from aligned numeric Series -> DTypeError ------------


def test_bool_column_filled_from_numeric_series_raises_dtype_error():
    s = _series([True, None, False])
    numeric_fill = _series([0, 1, 0])
    with pytest.raises(DTypeError):
        s.fillna(numeric_fill)
    with pytest.raises(DTypeError):
        s.where(_series([True, False, True]), numeric_fill)
    with pytest.raises(DTypeError):
        s.mask(_series([False, True, False]), numeric_fill)
    # Matching bool Series still succeeds
    assert s.fillna(_series([False, True, False])).to_list() == [True, True, False]


# --- DataFrame.fillna single-budget multi-column behavior --------------------


def test_dataframe_fillna_multi_column_single_budget():
    df = DataFrame({
        "a": [1.0, None, 3.0],
        "b": [None, 2.0, None],
        "c": [10, 20, 30],
    })
    out = df.fillna(0.0)
    assert out["a"].to_list() == [1.0, 0.0, 3.0]
    assert out["b"].to_list() == [0.0, 2.0, 0.0]
    assert out["c"].to_list() == [10, 20, 30]
    # Limit applies per column consistently under the shared budget
    limited = df.fillna(9.0, limit=1)
    assert limited["a"].to_list() == [1.0, 9.0, 3.0]
    assert limited["b"].to_list()[0] == 9.0
    assert limited["b"].isna().to_list() == [False, False, True]


# --- ChunkedArray mismatched chunk row count & DirectText fallback -----------


def test_chunked_array_mismatched_row_count_raises(monkeypatch):
    class LyingChunkedArray:
        def __init__(self):
            self._chunks = [pa.array([1, 2]), pa.array([3])]
            self.type = pa.int64()
            self.num_chunks = len(self._chunks)

        def __len__(self):
            return 10  # lies about total row count vs sum(chunk rows) == 3

        def chunk(self, i):
            return self._chunks[i]

    monkeypatch.setattr(pa, "ChunkedArray", LyingChunkedArray)
    with pytest.raises(ValueError, match="declared 10 rows, but its chunks hold 3"):
        DataFrame({"x": LyingChunkedArray()})


def test_pandas_string_array_without_ndarray_falls_back(monkeypatch):
    # A pandas StringArray without `_ndarray` (e.g. pandas 3 Arrow-backed StringArray
    # or a custom StringArray-typed backing) must fall back to public list conversion
    # instead of raising an attribute error in DirectText.
    s = pd.Series(pd.array(["a", None, "c"], dtype="string"))
    df = DataFrame({"s": s})
    assert df["s"].to_list() == ["a", NA, "c"]

    arr = pd.array(["x", None, "z"], dtype="string[python]")
    arr_type = type(arr)
    getattribute = arr_type.__getattribute__

    def without_ndarray(self, name):
        if self is arr and name == "_ndarray":
            raise AttributeError(name)
        return getattribute(self, name)

    monkeypatch.setattr(arr_type, "__getattribute__", without_ndarray)
    assert not hasattr(arr, "_ndarray")
    df_fallback = DataFrame({"s": pd.Series(arr)})
    assert df_fallback["s"].to_list() == ["x", NA, "z"]


# --- byte-identical Python bounded-frame error messages ----------------------


def test_python_bounded_frame_error_messages():
    data = {"close": [float(i) for i in range(1, 21)]}

    # Empty max_lookback list
    with pytest.raises(
        ValueError,
        match=r"max_lookback=\[\] declares no directive — pass the directives the frame "
              r"computes, or an int \(max_lookback=0 for none\)",
    ):
        DataFrame(data, window=3, max_lookback=[])

    # Declarable conflict with data column -> df.rename(...) hint
    with pytest.raises(
        ValueError,
        match=r"cannot declare '1\.0': its column name '1' is a data column of this "
              r"DataFrame\. Rename the data column — df\.rename\(columns=\{'1': "
              r"'1_data'\}\) — or declare another directive\.",
    ):
        DataFrame(
            {"close": [10.0, 20.0, 30.0, 40.0], "1": [1.0, 2.0, 3.0, 4.0]},
            window=2,
            max_lookback=["1.0"],
        )

    # Bound rejection on-demand (undeclared lookback exceeded) -> max_lookback hint
    w = DataFrame(data, window=5, max_lookback=["ma:5"])
    with pytest.raises(
        ValueError,
        match=r"cannot compute 'mom:10' on this windowed frame: it reads 10 rows before each "
              r"row, more than the 5 it keeps \(max_lookback\)\. Declare it when constructing "
              r"the frame — DataFrame\(data, window=5, max_lookback=\[\.\.\., 'mom:10'\]\) — "
              r"and read its column df\['mom:10'\], or compute it on an unbounded frame\.",
    ):
        w.exec("mom:10")

    # Bound rejection on declared recursive directive via exec -> df['...'] hint
    w_ema = DataFrame(data, window=5, max_lookback=["ema:5"])
    with pytest.raises(
        ValueError,
        match=r"cannot compute 'ema:5' from this windowed frame's rows: each of its values "
              r"depends on every row before it, and the frame keeps only its last \d+ rows\. "
              r"It is declared — read its column df\['ema:5'\]\.",
    ):
        w_ema.exec("ema:5")

    # Kept margin exceeded when re-windowing an already-cached frame
    unbounded = DataFrame(data)
    _ = unbounded["ma:10"]
    with pytest.raises(
        ValueError,
        match=r"cannot keep 'ma:10' on a windowed frame with max_lookback=3: it reads 9 rows "
              r"before each row\. Declare it in max_lookback, or drop the column first\.",
    ):
        DataFrame(unbounded, window=3, max_lookback=3)
