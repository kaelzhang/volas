import math

import numpy as np
import pytest

import volas


def assert_states(series, missing, nan):
    assert series.isna().to_list() == missing
    assert series.isnan().to_list() == nan
    for value, is_na, is_nan in zip(series.to_list(), missing, nan):
        if is_na:
            assert value is volas.NA
        elif is_nan:
            assert math.isnan(value)


@pytest.mark.parametrize("make", [list, tuple, lambda values: np.asarray(values, dtype=object)])
def test_python_cells_separate_missing_from_nan(make):
    source = make([1.0, None, float("nan"), float("inf")])
    col = volas.DataFrame({"x": source})["x"]
    assert_states(col, [False, True, False, False], [False, False, True, False])
    masked = volas.DataFrame({"x": source}, nan_to_na=True)["x"]
    assert_states(masked, [False, True, True, False], [False] * 4)
    assert masked.to_list()[-1] == math.inf


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_dict_series_uses_the_same_nan_override_as_frame(dtype):
    source = volas.DataFrame({"x": [1.0, None, np.nan, np.inf]}, dtype=dtype)
    for mode in (None, False, True):
        via_dict = volas.DataFrame({"x": source["x"]}, nan_to_na=mode)["x"]
        via_frame = volas.DataFrame(source, nan_to_na=mode)["x"]
        for col in (via_dict, via_frame):
            assert col.dtype == dtype
            assert_states(col, [False, True, mode is True, False], [False, False, mode is not True, False])
            assert col.to_list()[-1] == math.inf
    assert_states(source["x"], [False, True, False, False], [False, False, True, False])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_numpy_width_and_source_mask(dtype):
    data = np.array([1.0, np.nan, np.nan], dtype=dtype)
    for source, missing, nan in [
        (data, [False] * 3, [False, True, True]),
        (np.ma.array(data, mask=[False, True, False]), [False, True, False], [False, False, True]),
    ]:
        col = volas.DataFrame({"x": source}, nan_to_na=False)["x"]
        assert col.dtype == dtype
        assert_states(col, missing, nan)
        masked = volas.DataFrame({"x": source}, nan_to_na=True)["x"]
        assert masked.dtype == dtype
        assert_states(masked, [False, True, True], [False] * 3)


@pytest.mark.parametrize("source_kind", ["list", "numpy", "masked", "arrow_dictionary"])
def test_float_source_to_text_formats_only_present_cells(source_kind):
    values = [1.25, np.nan, -np.inf, np.nan]
    if source_kind == "list":
        source = values[:-1] + [None]
    elif source_kind == "numpy":
        source = np.array(values[:-1], dtype=np.float32)
    elif source_kind == "masked":
        source = np.ma.array(values, mask=[False, False, False, True], dtype=np.float64)
    else:
        pa = pytest.importorskip("pyarrow")
        keys = pa.array([0, 1, 2, None], type=pa.int8())
        source = pa.DictionaryArray.from_arrays(keys, pa.array(values[:-1], type=pa.float32()))

    for mode in (False, True):
        col = volas.DataFrame({"x": source}, dtype="str", nan_to_na=mode)["x"]
        expected = ["1.25", volas.NA if mode else "NaN", "-inf"]
        if source_kind != "numpy":
            expected.append(volas.NA)
        assert col.to_list() == expected


def test_numpy_string_declared_sentinel_and_masked_object_payload():
    strings = np.array(["one", None, ""], dtype=np.dtypes.StringDType(na_object=None))
    assert volas.DataFrame({"x": strings}, nan_to_na=False)["x"].to_list() == ["one", volas.NA, ""]
    scalar = np.array(np.nan, dtype=np.dtypes.StringDType(na_object=np.nan))
    assert volas.DataFrame({"x": ["one", scalar]})["x"].to_list() == ["one", volas.NA]

    class Unread:
        def __float__(self):
            raise AssertionError("masked value was read")

    values = np.array([1.0, Unread(), np.nan], dtype=object)
    source = np.ma.array(values, mask=[False, True, False])
    col = volas.DataFrame({"x": source})["x"]
    assert_states(col, [False, True, False], [False, False, True])


def test_pandas_numpy_and_object_apply_the_same_rule_in_both_entry_points():
    pd = pytest.importorskip("pandas")
    source = pd.DataFrame({
        "numbers": pd.Series([1.0, np.nan], dtype="float32"),
        "flags": pd.Series([True, np.nan], dtype=object),
    })
    for make in (lambda **kw: volas.DataFrame(dict(source.items()), **kw),
                 lambda **kw: volas.DataFrame.from_pandas(source, **kw)):
        default = make()
        assert default["numbers"].dtype == "float32"
        assert_states(default["numbers"], [False, True], [False, False])
        assert default["flags"].dtype == "bool"
        assert default["flags"].to_list() == [True, volas.NA]
        preserved = make(nan_to_na=False)
        for key in source:
            assert_states(preserved[key], [False, False], [False, True])


def test_only_the_real_pandas_missing_singleton_is_recognized():
    pd = pytest.importorskip("pandas")
    spoof = type("NAType", (), {})
    integer = type("NAType", (int,), {})
    value = 2**53 + 1
    assert volas.DataFrame({"x": [integer(value), pd.NA]})["x"].to_list() == [value, volas.NA]
    with pytest.raises(TypeError):
        volas.DataFrame({"x": [1, spoof()]})
    with pytest.raises(ValueError, match="exactly representable"):
        volas.DataFrame({"x": [integer(value), np.nan]})
    with pytest.raises(TypeError):
        volas.DataFrame({"x": [pd.Timestamp(1), np.nan]})
    assert volas.DataFrame({"x": [pd.Timestamp(1), pd.NaT]})["x"].isna().to_list() == [False, True]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_pandas_nullable_float_keeps_physical_validity(dtype):
    pd = pytest.importorskip("pandas")
    source = pd.arrays.FloatingArray(np.array([1.0, np.nan, np.nan], dtype=dtype),
                                    np.array([False, True, False]))
    frame = pd.DataFrame({"x": source})
    default = volas.DataFrame.from_pandas(frame)["x"]
    assert default.dtype == dtype
    assert_states(default, [False, True, False], [False, False, True])
    assert_states(volas.DataFrame.from_pandas(frame, nan_to_na=False)["x"],
                  [False, True, False], [False, False, True])
    assert_states(volas.DataFrame.from_pandas(frame, nan_to_na=True)["x"],
                  [False, True, True], [False] * 3)


def test_pandas_categorical_codes_keep_integer_precision_and_all_missing_string_dtype():
    pd = pytest.importorskip("pandas")
    large = 2**53 + 1
    integers = pd.Categorical.from_codes([0, -1, 1], categories=pd.Index([large, large + 2], dtype="int64"))
    strings = pd.Categorical.from_codes([-1, -1, -1], categories=pd.Index(["a"], dtype="string[python]"))
    source = pd.DataFrame({"numbers": integers, "strings": strings})
    for frame in (volas.DataFrame.from_pandas(source), volas.DataFrame(dict(source.items()))):
        assert frame["numbers"].dtype == "int64"
        assert frame["numbers"].to_list() == [large, volas.NA, large + 2]
        assert frame["strings"].dtype == "str"
        assert frame["strings"].to_list() == [volas.NA] * 3


def test_pandas_sparse_nan_fill_honours_nan_to_na_override():
    pd = pytest.importorskip("pandas")
    source = pd.arrays.SparseArray(np.array([1.25, np.nan, np.inf], dtype=np.float32), fill_value=np.nan)
    for mode in (None, True):
        col = volas.DataFrame({"x": source}, nan_to_na=mode)["x"]
        assert col.dtype == "float32"
        assert_states(col, [False, True, False], [False] * 3)
        assert col.to_list()[-1] == math.inf
    preserved = volas.DataFrame({"x": source}, nan_to_na=False)["x"]
    assert preserved.dtype == "float32"
    assert_states(preserved, [False, False, False], [False, True, False])
    assert preserved.to_list()[-1] == math.inf


@pytest.mark.parametrize("width", [32, 64])
def test_arrow_float_borrow_and_repack_use_independent_validity(width):
    pa = pytest.importorskip("pyarrow")
    from test.test_arrow_import_budget import _find_exact_cap

    dtype = pa.float32() if width == 32 else pa.float64()
    dense = pa.array([1.0, np.nan], type=dtype)
    dense_large = pa.array([1.0] * 1000 + [np.nan], type=dtype)
    # Borrowed producer payload stays outside max_bytes (M10); only the Volas-owned
    # O(1) keepalive Arc metadata is charged (V-09), identical across row counts.
    borrow_cap = _find_exact_cap(lambda cap: volas.Series.from_arrow(dense, max_bytes=cap), 2048)
    borrow_cap_large = _find_exact_cap(lambda cap: volas.Series.from_arrow(dense_large, max_bytes=cap), 2048)
    assert borrow_cap == borrow_cap_large > 0, (borrow_cap, borrow_cap_large)
    with pytest.raises(ValueError, match=f"max_bytes={borrow_cap - 1}"):
        volas.Series.from_arrow(dense, max_bytes=borrow_cap - 1)
    borrowed = volas.Series.from_arrow(dense, max_bytes=borrow_cap)
    exported = borrowed.to_arrow()
    assert exported.type == dtype
    assert exported.buffers()[1].address == dense.buffers()[1].address
    assert_states(borrowed, [False, False], [False, True])
    copied = volas.Series.from_arrow(dense, copy=True).to_arrow()
    assert copied.buffers()[1].address != dense.buffers()[1].address

    # Remasked borrow charges keepalive + materialized Validity (bitmap words + O(1) owner header).
    # Growing from 2 rows (1 u64 word = 8 B) to 1001 rows (16 u64 words = 128 B) adds exactly 120 B.
    remask_cap = _find_exact_cap(
        lambda cap: volas.Series.from_arrow(dense, nan_to_na=True, max_bytes=cap), 2048
    )
    remask_cap_large = _find_exact_cap(
        lambda cap: volas.Series.from_arrow(dense_large, nan_to_na=True, max_bytes=cap), 2048
    )
    assert remask_cap_large - remask_cap == 120, (remask_cap, remask_cap_large)
    with pytest.raises(ValueError, match=f"max_bytes={remask_cap - 1}"):
        volas.Series.from_arrow(dense, nan_to_na=True, max_bytes=remask_cap - 1)
    remasked = volas.Series.from_arrow(dense, nan_to_na=True, max_bytes=remask_cap)
    assert_states(remasked, [False, True], [False, False])
    assert remasked.to_arrow().buffers()[1].address == dense.buffers()[1].address

    sliced = pa.array([2.0, 1.0, None, np.nan, 0.0], type=dtype).slice(1, 3)
    for copy in (False, True):
        col = volas.Series.from_arrow(sliced, copy=copy, nan_to_na=False)
        assert_states(col, [False, True, False], [False, False, True])
        arrow = col.to_arrow()
        assert arrow.type == dtype
        assert arrow.is_null().to_pylist() == [False, True, False]
        assert math.isnan(arrow[2].as_py())


def test_arrow_dictionary_chunks_and_c_stream_preserve_leaf_and_key_validity():
    pa = pytest.importorskip("pyarrow")
    keys = pa.array([3, 0, 1, None, 2, 3], type=pa.int8()).slice(1, 4)
    dictionary = pa.DictionaryArray.from_arrays(keys, pa.array([1.0, None, np.nan, 2.0]))
    chunks = pa.chunked_array([dictionary.slice(0, 2), dictionary.slice(2)])
    table = pa.table({"x": chunks})
    for mode in (False, True):
        for col in (
            volas.Series.from_arrow(dictionary, nan_to_na=mode),
            volas.Series.from_arrow(chunks, nan_to_na=mode),
            volas.DataFrame({"x": chunks}, nan_to_na=mode)["x"],
            volas.DataFrame.from_arrow(table.to_reader(), nan_to_na=mode)["x"],
        ):
            assert_states(col, [False, True, True, mode], [False, False, False, not mode])
    assert_states(volas.DataFrame({"x": dictionary})["x"],
                  [False, True, True, False], [False, False, False, True])


def test_pandas_arrow_backing_and_parquet_use_arrow_validity(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pd = pytest.importorskip("pandas")
    source = pa.array([1.0, None, np.nan], type=pa.float32())
    pdata = pd.array(source, dtype=pd.ArrowDtype(source.type))
    for mode in (False, True):
        frame = volas.DataFrame.from_pandas(pd.DataFrame({"x": pdata}), nan_to_na=mode)
        assert frame["x"].dtype == "float32"
        assert_states(frame["x"], [False, True, mode], [False, False, not mode])

    path = tmp_path / "values.parquet"
    pq.write_table(pa.table({"x": source}), path)
    table = pq.read_table(path)
    for mode in (False, True):
        assert_states(volas.DataFrame.from_arrow(table, nan_to_na=mode)["x"],
                      [False, True, mode], [False, False, not mode])


def test_masked_timestamp_payload_is_skipped_and_valid_minimum_is_refused():
    pa = pytest.importorskip("pyarrow")
    raw = np.array([np.iinfo(np.int64).min, 17], dtype="<i8")
    instant = pa.timestamp("ns")
    for copy in (False, True):
        hidden = pa.Array.from_buffers(instant, 2, [pa.py_buffer(b"\x02"), pa.py_buffer(raw)])
        col = volas.Series.from_arrow(hidden, copy=copy)
        assert col.isna().to_list() == [True, False]
        assert col.to_arrow().cast(pa.int64()).to_pylist() == [None, 17]
        visible = pa.Array.from_buffers(instant, 2, [None, pa.py_buffer(raw)])
        with pytest.raises(OverflowError):
            volas.Series.from_arrow(visible, copy=copy)

    dates = raw.view("datetime64[ns]")
    for source in (dates, dates.astype("datetime64[us]")):
        expected = volas.DataFrame({"x": source})["x"]
        assert expected.isna().to_list() == [True, False]
        for mask in ([True, False], [False, False]):
            masked = np.ma.array(source, mask=mask)
            col = volas.DataFrame({"x": masked})["x"]
            assert col.to_list() == expected.to_list()


def test_csv_tokens_precede_float_inference_and_override(tmp_path):
    path = tmp_path / "values.csv"
    path.write_text("x,row\n1,0\n,1\nNaN,2\nMISSING,3\ninf,4\n", encoding="utf-8")
    for keep_default_na in (False, True):
        source = dict(na_values=["MISSING"], keep_default_na=keep_default_na)
        col = volas.read_csv(path, **source)["x"]
        assert col.dtype == "float64"
        assert_states(col, [False, True, False, True, False], [False, False, True, False, False])
        assert col.to_list()[-1] == math.inf
        assert_states(volas.read_csv(path, **source, nan_to_na=True)["x"],
                      [False, True, True, True, False], [False] * 5)
    assert_states(volas.read_csv(path, na_values=["NaN", "MISSING"], nan_to_na=False)["x"],
                  [False, True, True, True, False], [False] * 5)


def test_csv_msvc_nan_spellings_stay_numeric(tmp_path):
    path = tmp_path / "values.csv"
    path.write_text("x,row\n1,0\n1.#IND,1\n-1.#IND,2\n1.#QNAN,3\n-1.#QNAN,4\n", encoding="utf-8")
    for mode in (False, True):
        col = volas.read_csv(path, nan_to_na=mode)["x"]
        assert col.dtype == "float64"
        assert_states(col, [False] + [mode] * 4, [False] + [not mode] * 4)
    col = volas.read_csv(path, na_values=["1.#IND"])["x"]
    assert_states(col, [False, True, False, False, False], [False, False, True, True, True])


def test_csv_date_and_inferred_columns_share_missing_tokens(tmp_path):
    path = tmp_path / "values.csv"
    path.write_text("x,d,row\n1,2024-01-01,0\n,,1\nMISSING,MISSING,2\n , ,3\n", encoding="utf-8")
    opts = dict(parse_dates=["d"], keep_default_na=False)
    with pytest.raises(ValueError):
        volas.read_csv(path, na_values=["MISSING"], **opts)
    frame = volas.read_csv(path, na_values=["MISSING", " "], **opts)
    for name in ("x", "d"):
        assert frame[name].isna().to_list() == [False, True, True, True]
    assert frame["x"].dtype == "int64"
    inferred = volas.read_csv(path, na_values=["MISSING"], keep_default_na=False)
    assert inferred["x"].to_list() == ["1", volas.NA, volas.NA, " "]
