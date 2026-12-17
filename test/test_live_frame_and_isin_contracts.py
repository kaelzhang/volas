"""Live frame state, membership filtering, fill operations, and interop."""

from collections import deque
import pickle
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import volas
from volas import DataFrame, DTypeError, NA, PrecisionLossError, Timestamp, to_datetime


def _series(values, dtype=None):
    return DataFrame({"v": values}, dtype=dtype)["v"]


# --- repr / to_string truncated 0-width and 1-width data columns -------------


def test_truncated_frame_zero_and_one_width_columns():
    n = 100
    df_empty = DataFrame({"": [""] * n, "a": ["x"] * n})
    rendered_repr = repr(df_empty)
    assert ".." in rendered_repr
    rendered_no_header = df_empty.to_string(max_rows=6, header=False)
    assert ".." in rendered_no_header
    lines = rendered_no_header.splitlines()
    row_lengths = {len(line) for line in lines}
    assert len(row_lengths) == 1

    rendered_no_index = df_empty.to_string(max_rows=6, header=False, index=False)
    assert ".." in rendered_no_index
    no_idx_lengths = {len(line) for line in rendered_no_index.splitlines()}
    assert len(no_idx_lengths) == 1


# --- recursive cached column after lossless dtype widening & pickle ----------


def test_recursive_cached_column_after_dtype_widening_matches_full_history_oracle():
    # Unbounded frame: int64 -> float64 dtype change on close with cached ema:3 + ma:3
    u = DataFrame({"close": np.arange(1, 9, dtype=np.int64)})
    _ = u["ema:3"]
    _ = u["ma:3"]
    u["close"] = u["close"].astype("float64")

    oracle_frame = DataFrame({"close": np.arange(1, 9, dtype=np.float64)})
    ema_oracle = oracle_frame["ema:3"].to_numpy()
    ma_oracle = oracle_frame["ma:3"].to_numpy()

    # Before refresh: copy and pickle match full-history oracle
    u_copied_before = u.copy()
    u_restored_before = pickle.loads(pickle.dumps(u))
    for frame in (u_copied_before, u_restored_before):
        np.testing.assert_array_equal(frame["ema:3"].to_numpy(), ema_oracle)
        np.testing.assert_array_equal(frame["ma:3"].to_numpy(), ma_oracle)

    # Single fulfill() refreshes all cached columns leaving 0 stale columns
    u.fulfill()
    assert u.ready
    _ = repr(u)
    _ = u.to_numpy()
    np.testing.assert_array_equal(u["ema:3"].to_numpy(), ema_oracle)
    np.testing.assert_array_equal(u["ma:3"].to_numpy(), ma_oracle)

    # After refresh: pickle matches copy() and full-history oracle
    u_copied_after = u.copy()
    u_restored_after = pickle.loads(pickle.dumps(u))
    u_copied_restored = pickle.loads(pickle.dumps(u_copied_after))
    for frame in (u_copied_after, u_restored_after, u_copied_restored):
        assert frame.ready
        np.testing.assert_array_equal(frame["ema:3"].to_numpy(), ema_oracle)
        np.testing.assert_array_equal(frame["ma:3"].to_numpy(), ma_oracle)

    # Bounded compacted frame: int64 -> float64 widening on visible window
    w = DataFrame(
        {"close": np.arange(1, 21, dtype=np.int64)},
        window=3,
        max_lookback=["ema:3"],
    )
    w.append(DataFrame({"close": np.arange(21, 41, dtype=np.int64)}))
    assert w._physical_height < 40

    visible_override = np.array([100.5, 101.5, 102.5], dtype=np.float64)
    w["close"] = visible_override

    full_close = np.concatenate([
        np.arange(1, 38, dtype=np.float64),
        visible_override,
    ])
    bounded_oracle = DataFrame({"close": full_close})["ema:3"].to_numpy()[-3:]

    copied = w.copy()
    restored = pickle.loads(pickle.dumps(w))

    assert restored.dtypes == copied.dtypes
    assert restored["close"].to_list() == copied["close"].to_list()
    for frame in (w, copied, restored):
        np.testing.assert_array_equal(frame["ema:3"].to_numpy(), bounded_oracle)


# --- fill_into 2-D stride overflow & isize::MIN rejection --------------------


def test_fill_into_rejects_strided_overflow_and_min_stride_without_writing():
    df = DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    sentinel = -999.0
    backing = np.full(8, sentinel, dtype=np.float64)
    max_aligned = sys.maxsize & ~7
    half_aligned = (sys.maxsize // 2) & ~7
    min_isize = -sys.maxsize - 1

    bad_targets = [
        # Single-axis overflow: (3 - 1) * max_aligned overflows isize
        np.lib.stride_tricks.as_strided(backing, shape=(3, 2), strides=(max_aligned, 8)),
        # Joint 2-D corner overflow: (3 - 1) * half_aligned + (2 - 1) * half_aligned overflows isize
        np.lib.stride_tricks.as_strided(backing, shape=(3, 2), strides=(half_aligned, half_aligned)),
        # isize::MIN row stride
        np.lib.stride_tricks.as_strided(backing, shape=(3, 2), strides=(min_isize, 8)),
    ]
    for target in bad_targets:
        with pytest.raises(ValueError, match="stride exceeds the addressable range"):
            df.fill_into(target)
        assert np.all(backing == sentinel)

    # Single-row frame with isize::MIN row stride is also rejected without writing
    df_one = DataFrame({"a": [1.0], "b": [2.0]})
    min_one = np.lib.stride_tricks.as_strided(backing, shape=(1, 2), strides=(min_isize, 8))
    with pytest.raises(ValueError, match="stride exceeds the addressable range"):
        df_one.fill_into(min_one)
    assert np.all(backing == sentinel)


# --- isin typed empty/all-NA probes, wide uint64 containers, object MaskedArray ---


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


def test_isin_wide_uint64_containers_range_and_object_masked_array():
    exact_big = 2**63
    inexact_big = 2**63 + 1

    s_f64 = _series([1.0, float(exact_big), 2.0, None], dtype="float64")
    s_i64 = _series([1, 2, None], dtype="int64")
    s_str = _series(["a", None], dtype="str")
    s_dt = to_datetime(["2024-01-01", None])
    df_f64 = DataFrame({"x": s_f64})

    exact_typed_containers = [
        pd.Series([1, exact_big], dtype="uint64"),
        pd.Index([1, exact_big], dtype="uint64"),
        pd.array([1, exact_big, None], dtype="UInt64"),
        pa.array([1, exact_big, None], type=pa.uint64()),
        pa.chunked_array([[1], [exact_big, None]], type=pa.uint64()),
        range(exact_big, exact_big + 1),
    ]
    for container in exact_typed_containers:
        has_na = not isinstance(container, (pd.Series, pd.Index, range))
        expected_f64 = (
            [False, True, False, False]
            if isinstance(container, range)
            else [True, True, False, has_na]
        )
        expected_i64 = (
            [False, False, False]
            if isinstance(container, range)
            else [True, False, has_na]
        )
        assert s_f64.isin(container).to_list() == expected_f64
        assert df_f64.isin(container)["x"].to_list() == expected_f64
        assert s_i64.isin(container).to_list() == expected_i64
        with pytest.raises(DTypeError):
            s_str.isin(container)
        with pytest.raises(DTypeError):
            s_dt.isin(container)

    inexact_containers = [
        pd.Series([inexact_big], dtype="uint64"),
        pd.Index([inexact_big], dtype="uint64"),
        pd.array([inexact_big], dtype="UInt64"),
        pa.array([inexact_big], type=pa.uint64()),
        pa.chunked_array([[inexact_big]], type=pa.uint64()),
        range(inexact_big, inexact_big + 1),
        np.ma.array([1, inexact_big], mask=[False, False], dtype=object),
    ]
    for container in inexact_containers:
        with pytest.raises(PrecisionLossError):
            s_f64.isin(container)
        with pytest.raises(PrecisionLossError):
            s_i64.isin(container)

    # Object MaskedArray follows untyped element-wise admission
    ma_obj = np.ma.array([1, exact_big], mask=[False, False], dtype=object)
    assert s_f64.isin(ma_obj).to_list() == [True, True, False, False]
    assert s_i64.isin(ma_obj).to_list() == [True, False, False]
    ma_none = np.ma.array([None], mask=[False], dtype=object)
    assert s_str.isin(ma_none).to_list() == [False, True]
    assert _series(["a"], dtype="str").isin(ma_none).to_list() == [False]

    # Zero-stride huge ndarray subclass must be rejected by MemoryError before iteration
    class SubArray(np.ndarray):
        pass

    base = np.array([1], dtype=np.uint64)
    huge = np.lib.stride_tricks.as_strided(base, shape=(10**12,), strides=(0,)).view(SubArray)
    with pytest.raises(MemoryError):
        s_i64.isin(huge)


def test_isin_arrow_dictionary_uint64_and_pandas_arrow_dtype():
    exact_big = 2**63
    inexact_big = 2**63 + 1

    s_f64 = _series([1.0, float(exact_big), 2.0, None], dtype="float64")
    s_i64 = _series([1, 2, None], dtype="int64")
    s_str = _series(["a", None], dtype="str")
    s_dt = to_datetime(["2024-01-01", None])
    df_f64 = DataFrame({"x": s_f64})

    dict_exact = pa.array([1, exact_big, None], type=pa.uint64()).dictionary_encode()
    dict_chunked = pa.chunked_array([dict_exact])
    pd_arrow_dict = pd.Series(
        [1, exact_big, None],
        dtype=pd.ArrowDtype(pa.dictionary(pa.int8(), pa.uint64())),
    )

    for container in (dict_exact, dict_chunked, pd_arrow_dict):
        assert s_f64.isin(container).to_list() == [True, True, False, True]
        assert df_f64.isin(container)["x"].to_list() == [True, True, False, True]
        assert s_i64.isin(container).to_list() == [True, False, True]
        with pytest.raises(DTypeError):
            s_str.isin(container)
        with pytest.raises(DTypeError):
            s_dt.isin(container)

    dict_inexact = pa.array([inexact_big], type=pa.uint64()).dictionary_encode()
    pd_arrow_inexact = pd.Series(
        [inexact_big],
        dtype=pd.ArrowDtype(pa.dictionary(pa.int8(), pa.uint64())),
    )
    for container in (dict_inexact, pa.chunked_array([dict_inexact]), pd_arrow_inexact):
        with pytest.raises(PrecisionLossError):
            s_f64.isin(container)
        with pytest.raises(PrecisionLossError):
            s_i64.isin(container)


def test_isin_pandas_containers_match_constructor_missing_semantics():
    s_str = _series(["1", "x", None], dtype="str")
    df_str = DataFrame({"a": s_str})

    str_containers = [
        pd.Series(["1", None]),
        pd.Index(["1", None]),
        pd.array(["1", None], dtype="str"),
        pd.Series(["1", None], dtype="category"),
        pd.Series(["1", float("nan")], dtype=object),
        pd.Series(["1", pd.NA], dtype=object),
    ]
    for container in str_containers:
        assert s_str.isin(container).to_list() == [True, False, True]
        assert df_str.isin(container)["a"].to_list() == [True, False, True]

    s_dt = to_datetime(["2020-01-01", "2020-01-02", None])
    df_dt = DataFrame({"t": s_dt})
    for container in (
        pd.Series(["2020-01-01", None]),
        pd.Series(["2020-01-01", float("nan")], dtype=object),
    ):
        assert s_dt.isin(container).to_list() == [True, False, True]
        assert df_dt.isin(container)["t"].to_list() == [True, False, True]

    # Object-dtype pandas Series treats float('nan') as NA, matching constructor semantics
    s_f64 = _series([1.0, float("nan"), None], dtype="float64")
    pd_obj_nan = pd.Series([1.0, float("nan")], dtype=object)
    ctor_col = DataFrame({"a": pd_obj_nan})["a"]
    assert s_f64.isin(pd_obj_nan).to_list() == [True, False, True]
    assert s_f64.isin(pd_obj_nan).to_list() == s_f64.isin(ctor_col).to_list()
    assert s_f64.isin(pd_obj_nan).to_list() == s_f64.isin(pd.Series([1.0, float("nan")])).to_list()

    # Wide ints + NaN in pandas object Series follow both NA and exact-f64 admission
    s_wide = _series([float(2**63), float("nan"), None], dtype="float64")
    assert s_wide.isin(pd.Series([2**63, float("nan")], dtype=object)).to_list() == [True, False, True]
    with pytest.raises(DTypeError):
        s_f64.isin(pd.Series([1.0, pd.NaT], dtype=object))


def test_isin_accepts_sets_and_rejects_generators_and_dict_views():
    s_i64 = _series([1, 2, 3, None], dtype="int64")
    s_f64 = _series([1.0, float(2**63), None], dtype="float64")
    s_dt = to_datetime(["2024-01-01 00:00:00", "2024-01-02 00:00:00", None])
    df_i64 = DataFrame({"x": s_i64})

    assert s_i64.isin({1, 3}).to_list() == [True, False, True, False]
    assert df_i64.isin({1, 3})["x"].to_list() == [True, False, True, False]
    assert s_i64.isin(frozenset([2, None])).to_list() == [False, True, False, True]
    assert df_i64.isin(frozenset([2, None]))["x"].to_list() == [False, True, False, True]
    assert s_i64.isin(set()).to_list() == [False, False, False, False]
    assert s_i64.isin(frozenset()).to_list() == [False, False, False, False]
    assert s_f64.isin({2**63, None}).to_list() == [False, True, True]
    assert s_dt.isin({"2024-01-01 00:00:00", "NaT"}).to_list() == [True, False, True]

    with pytest.raises(DTypeError):
        s_i64.isin({1, "a"})
    with pytest.raises(PrecisionLossError):
        s_f64.isin({2**63 + 1})

    mapping = {1: "a", 2: "b"}
    bad_inputs = [
        (x for x in [1, 2]),
        mapping.keys(),
        mapping.values(),
        mapping.items(),
        mapping,
        DataFrame({"x": [1, 3]}),
        pd.DataFrame({"x": [1, 3]}),
        "12",
        1,
    ]
    for bad in bad_inputs:
        with pytest.raises(TypeError, match=r"only list-like objects and sets are allowed to be passed to isin\(\)"):
            s_i64.isin(bad)
        with pytest.raises(TypeError, match=r"only list-like objects and sets are allowed to be passed to isin\(\)"):
            df_i64.isin(bad)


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
    assert s.fillna(_series([False, True, False])).to_list() == [True, True, False]


# --- DataFrame.fillna multi-column values and limit --------------------------


def test_dataframe_fillna_multi_column_values_and_limit():
    df = DataFrame({
        "a": [1.0, None, 3.0],
        "b": [None, 2.0, None],
        "c": [10, 20, 30],
    })
    out = df.fillna(0.0)
    assert out["a"].to_list() == [1.0, 0.0, 3.0]
    assert out["b"].to_list() == [0.0, 2.0, 0.0]
    assert out["c"].to_list() == [10, 20, 30]
    limited = df.fillna(9.0, limit=1)
    assert limited["a"].to_list() == [1.0, 9.0, 3.0]
    assert limited["b"].to_list()[0] == 9.0
    assert limited["b"].isna().to_list() == [False, False, True]


# --- ChunkedArray mismatched chunk row count ---------------------------------


def test_chunked_array_mismatched_row_count_raises(monkeypatch):
    class LyingChunkedArray:
        def __init__(self):
            self._chunks = [pa.array([1, 2]), pa.array([3])]
            self.type = pa.int64()
            self.num_chunks = len(self._chunks)

        def __len__(self):
            return 10

        def chunk(self, i):
            return self._chunks[i]

    monkeypatch.setattr(pa, "ChunkedArray", LyingChunkedArray)
    with pytest.raises(ValueError, match="declared 10 rows, but its chunks hold 3"):
        DataFrame({"x": LyingChunkedArray()})


# --- Python bounded-frame error messages -------------------------------------


def test_python_bounded_frame_error_messages():
    data = {"close": [float(i) for i in range(1, 21)]}

    with pytest.raises(
        ValueError,
        match=r"window lookback directives must not be empty\. Pass max_lookback=0 for an empty lookback\.",
    ):
        DataFrame(data, window=3, max_lookback=[])

    with pytest.raises(
        ValueError,
        match=r"cannot declare '1\.0': its column name '1' is a data column of this "
              r"frame\. Rename the data column or declare another directive\. "
              r'For example, df\.rename\(columns=\{"1": "1_data"\}\)\.',
    ):
        DataFrame(
            {"close": [10.0, 20.0, 30.0, 40.0], "1": [1.0, 2.0, 3.0, 4.0]},
            window=2,
            max_lookback=["1.0"],
        )

    w = DataFrame(data, window=5, max_lookback=["ma:5"])
    with pytest.raises(
        ValueError,
        match=r"cannot compute 'mom:10' on this windowed frame: it reads 10 rows before each "
              r"row, more than the 5 rows kept\. Declare it when constructing "
              r"the frame, or compute it on an unbounded frame\. Use "
              r"DataFrame\(data, window=5, max_lookback=\[\.\.\., 'mom:10'\]\) "
              r"and read df\['mom:10'\]\.",
    ):
        w.exec("mom:10")

    w_ema = DataFrame(data, window=5, max_lookback=["ema:5"])
    with pytest.raises(
        ValueError,
        match=r"cannot compute 'ema:5' from this windowed frame's rows: each of its values "
              r"depends on every row before it, and the frame keeps only its last \d+ rows\. "
              r"It is declared — read its column 'ema:5'\. Use df\['ema:5'\]\.",
    ):
        w_ema.exec("ema:5")

    unbounded = DataFrame(data)
    _ = unbounded["ma:10"]
    with pytest.raises(
        ValueError,
        match=r"cannot keep 'ma:10' on a windowed frame with lookback=3: it reads 9 rows "
              r"before each row\. Declare it in the window lookback, or drop the column first\. "
              r'Add "ma:10" to max_lookback or drop the column first\.',
    ):
        DataFrame(unbounded, window=3, max_lookback=3)


@pytest.mark.parametrize("container", [list, tuple, set, frozenset])
def test_text_membership_accepts_nonempty_native_containers(container):
    frame = DataFrame({"text": ["x", "y", None]})
    probe = container(["x"])
    assert frame["text"].isin(probe).to_list() == [True, False, False]
    assert frame.isin(probe)["text"].to_list() == [True, False, False]


def test_empty_range_and_arrow_null_probes_are_typeless():
    frame = DataFrame({"text": ["x", "y", None]})
    for probe in (range(0), pa.nulls(0), pa.chunked_array([pa.nulls(0)])):
        assert frame["text"].isin(probe).to_list() == [False, False, False]
        assert frame.isin(probe)["text"].to_list() == [False, False, False]
    assert frame.isin(pa.chunked_array([pa.nulls(1)]))["text"].to_list() == [False, False, True]
    for probe in (range(1), np.array([], dtype=np.float64), pa.array([], type=pa.float64())):
        with pytest.raises(DTypeError):
            frame["text"].isin(probe)
        with pytest.raises(DTypeError):
            frame.isin(probe)
