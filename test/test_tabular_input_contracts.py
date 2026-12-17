"""Preserve column and index types at the pandas and Arrow boundaries."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from test.test_arrow_import_budget import _stream_directory_bytes

import volas


@pytest.mark.parametrize("arrow_type", ["ns", "us", "tz", "date32"])
@pytest.mark.parametrize("entry", ["constructor", "from_pandas", "to_datetime"])
def test_pandas_arrow_instants_preserve_dtype_and_missing_value(arrow_type, entry):
    pa = pytest.importorskip("pyarrow")
    kind, value, expected = {
        "ns": (pa.timestamp("ns"), pd.Timestamp(1), volas.Timestamp(1, tz="UTC")),
        "us": (pa.timestamp("us"), pd.Timestamp(1000), volas.Timestamp(1000, tz="UTC")),
        "tz": (pa.timestamp("ns", tz="UTC"), pd.Timestamp(1, tz="UTC"), volas.Timestamp(1, tz="UTC")),
        "date32": (pa.date32(), date(2024, 1, 1), volas.Timestamp("2024-01-01", tz="UTC")),
    }[arrow_type]
    source = pd.Series([value, None], dtype=pd.ArrowDtype(kind))
    if entry == "constructor":
        col = volas.DataFrame({"x": source})["x"]
    elif entry == "from_pandas":
        col = volas.DataFrame.from_pandas(pd.DataFrame({"x": source}))["x"]
    else:
        col = volas.to_datetime(source)
    assert col.dtype == "datetime64[ns]"
    assert col.to_list() == [expected, volas.NA]


@pytest.mark.parametrize("entry", ["constructor", "from_pandas"])
def test_pandas_arrow_index_preserves_timestamp_labels(entry):
    pa = pytest.importorskip("pyarrow")
    idx = pd.Index([pd.Timestamp(1)], dtype=pd.ArrowDtype(pa.timestamp("ns")), name="time")
    if entry == "constructor":
        frame = volas.DataFrame({"x": [5]}, index=idx)
    else:
        frame = volas.DataFrame.from_pandas(pd.DataFrame({"x": [5]}, index=idx))
    assert frame.to_pandas().index.equals(pd.DatetimeIndex([pd.Timestamp(1)], name="time"))


@pytest.mark.parametrize("dtype", ["str", "string", "object"])
@pytest.mark.parametrize("entry", ["constructor", "from_pandas"])
def test_empty_pandas_string_index_keeps_labels_kind(dtype, entry):
    idx = pd.Index([], dtype=dtype, name="ticker")
    if entry == "constructor":
        frame = volas.DataFrame({"x": []}, index=idx)
    else:
        frame = volas.DataFrame.from_pandas(pd.DataFrame({"x": []}, index=idx))
    assert frame.index.dtype.kind == "O"
    assert frame.to_pandas().index.name == ("ticker" if entry == "from_pandas" else None)


@pytest.mark.parametrize("backend", ["numpy", "numpy_nullable"])
def test_empty_string_index_roundtrips_through_pandas(backend):
    original = volas.DataFrame({"x": [1]}, index=["A"]).iloc[:0]
    restored = volas.DataFrame.from_pandas(original.to_pandas(dtype_backend=backend))
    assert restored.index.dtype.kind == "O"
    assert restored.equals(original)


@pytest.mark.parametrize(("dtype", "value"), [("UInt8", 255), ("UInt64", 2**53 + 1), ("uint64[pyarrow]", 2**53 + 1)])
def test_nullable_unsigned_pandas_input_preserves_exact_integers(dtype, value):
    if "[pyarrow]" in dtype:
        pytest.importorskip("pyarrow")
    data = pd.array([value, None], dtype=dtype)
    frame = volas.DataFrame({"x": data})
    assert frame["x"].dtype == "int64"
    assert frame["x"].to_list() == [value, volas.NA]
    assert frame.equals(volas.DataFrame.from_pandas(pd.DataFrame({"x": data})))


@pytest.mark.parametrize("dtype", ["UInt64", "uint64[pyarrow]"])
def test_nullable_unsigned_pandas_input_rejects_unsigned_overflow(dtype):
    if "[pyarrow]" in dtype:
        pytest.importorskip("pyarrow")
    data = pd.array([2**63, None], dtype=dtype)
    with pytest.raises(OverflowError):
        volas.DataFrame({"x": data})


@pytest.mark.parametrize(("value", "arrow_dtype", "dtype"), [(1.25, "float64", "float64"), (7, "int64", "int64"), ("A", "string", "str")])
def test_arrow_array_with_null_is_a_dict_column(value, arrow_dtype, dtype):
    pa = pytest.importorskip("pyarrow")
    col = volas.DataFrame({"x": pa.array([value, None], type=pa.type_for_alias(arrow_dtype))})["x"]
    assert col.dtype == dtype
    assert col.to_list() == [value, volas.NA]
    assert col.isna().to_list() == [False, True]


@pytest.mark.parametrize("values", [pd.array([1, None], dtype="Int64"), [1, pd.NA]])
def test_pandas_missing_symbol_is_consistent_in_lists_and_nullable_arrays(values):
    assert volas.DataFrame({"x": values})["x"].to_list() == [1, volas.NA]


@pytest.mark.parametrize("entry", ["constructor", "set_index", "from_pandas"])
def test_int32_index_labels_widen_without_loss(entry):
    labels = np.array([-7, 3], dtype="int32")
    if entry == "constructor":
        frame = volas.DataFrame({"x": [10, 20]}, index=labels)
    elif entry == "set_index":
        frame = volas.DataFrame({"x": [10, 20], "key": labels}).set_index("key")
    else:
        frame = volas.DataFrame.from_pandas(pd.DataFrame({"x": [10, 20]}, index=labels))
    assert frame.index.dtype == np.dtype("int64")
    assert frame.index.tolist() == [-7, 3]


@pytest.mark.parametrize(
    ("entry", "value", "message"),
    [
        (volas.Series.from_arrow, 1, "__arrow_c_array__"),
        (volas.DataFrame.from_arrow, {}, "__arrow_c_stream__"),
        (volas.DataFrame.from_pandas, pd.Series([1]), "pandas.DataFrame"),
    ],
)
def test_import_requires_the_declared_protocol(entry, value, message):
    with pytest.raises(TypeError, match=message):
        entry(value)


def test_arrow_chunked_array_import_preserves_all_chunks():
    pa = pytest.importorskip("pyarrow")
    data = pa.chunked_array([[7], [None, 9]])
    assert volas.Series.from_arrow(data).to_list() == [7, volas.NA, 9]


@pytest.mark.parametrize(
    ("bounds", "labels"),
    [
        ((2**63, 2**63, 1), []),
        ((-2**63 - 1, -2**63 - 1, -1), []),
        ((0, 0, 2**128), []),
        ((2, 3, 2**128), [2]),
        ((2, 1, -(2**128)), [2]),
    ],
)
def test_pandas_range_ignores_unrepresentable_unused_parameters(bounds, labels):
    idx = pd.RangeIndex(*bounds, name="rows")
    restored = volas.DataFrame.from_pandas(pd.DataFrame({"x": labels}, index=idx))
    assert restored.index.tolist() == labels
    assert restored.to_pandas().index.name == "rows"


@pytest.mark.parametrize(
    ("value", "expected", "dtype"),
    [(True, True, "bool"), ("A", "A", "str"), (2**53 + 1, 2**53 + 1, "int64"),
     (pd.Timestamp(1), volas.Timestamp(1, tz="UTC"), "datetime64[ns]")],
)
def test_pandas_object_nan_is_missing_before_column_inference(value, expected, dtype):
    source = pd.DataFrame({"x": pd.Series([value, np.nan], dtype=object)})
    imported = volas.DataFrame.from_pandas(source)["x"]
    assert imported.dtype == dtype
    assert imported.to_list() == [expected, volas.NA]


def test_pandas_arrow_index_keeps_its_display_zone():
    pa = pytest.importorskip("pyarrow")
    zone = "America/New_York"
    instant = pd.Timestamp("2024-01-01 01:00", tz=zone)
    index = pd.Index([instant], dtype=pd.ArrowDtype(pa.timestamp("ns", tz=zone)))
    source = pd.DataFrame({"x": [1]}, index=index)
    for converted in (volas.DataFrame.from_pandas(source), volas.DataFrame({"x": [1]}, index=index)):
        assert converted.tz == zone
        assert converted.to_pandas().index.equals(pd.DatetimeIndex([instant]))


def test_pandas_object_numpy_nan_is_missing_before_column_inference():
    source = pd.DataFrame({"x": pd.Series([np.float32("nan"), "A", float("nan")], dtype=object)})
    assert volas.DataFrame.from_pandas(source)["x"].to_list() == [volas.NA, "A", volas.NA]


def test_arrow_chunked_series_obeys_the_import_budget():
    from test.test_arrow_import_budget import _assert_over_max_bytes, _find_exact_cap

    pa = pytest.importorskip("pyarrow")
    chunks = pa.chunked_array([[1.0], [2.0]])
    peak = _find_exact_cap(lambda cap: volas.Series.from_arrow(chunks, max_bytes=cap), 4096)
    assert peak > 16, peak
    assert _assert_over_max_bytes(
        lambda: volas.Series.from_arrow(chunks, max_bytes=peak - 1), peak - 1
    ) >= peak
    assert volas.Series.from_arrow(chunks, max_bytes=peak).to_list() == [1.0, 2.0]

    # Adding 998 more f64 rows across the same 2 chunks adds exactly 998 * 8 bytes.
    big = pa.chunked_array([[1.0] * 500, [2.0] * 500])
    big_peak = _find_exact_cap(lambda cap: volas.Series.from_arrow(big, max_bytes=cap), peak + 998 * 8 + 512)
    assert big_peak == peak + 998 * 8, (big_peak, peak)

    # Inside one chunk-vector capacity bucket (9..16 chunks), peak scales linearly per chunk.
    nine = pa.chunked_array([[1.0]] * 9)
    ten = pa.chunked_array([[1.0]] * 10)
    many = pa.chunked_array([[1.0]] * 16)
    nine_peak = _find_exact_cap(lambda cap: volas.Series.from_arrow(nine, max_bytes=cap), 8192)
    ten_peak = _find_exact_cap(lambda cap: volas.Series.from_arrow(ten, max_bytes=cap), 8192)
    per_chunk = ten_peak - nine_peak
    assert per_chunk > 8, (nine_peak, ten_peak)
    many_peak = _find_exact_cap(
        lambda cap: volas.Series.from_arrow(many, max_bytes=cap), nine_peak + 7 * per_chunk + 512
    )
    assert many_peak == nine_peak + 7 * per_chunk and many_peak > peak, (many_peak, nine_peak, ten_peak, peak)


def test_a_missing_int32_label_is_rejected():
    with pytest.raises(ValueError, match="missing"):
        volas.DataFrame({"x": [1]}, index=pd.array([None], dtype="Int32"))


def test_arrow_array_is_a_column_assignment_value():
    pa = pytest.importorskip("pyarrow")
    frame = volas.DataFrame({"x": [1, 2]})
    frame["y"] = pa.array([7, None], type=pa.int64())
    assert frame["y"].to_list() == [7, volas.NA]


def test_pandas_nullable_unsigned_is_a_column_assignment_value():
    frame = volas.DataFrame({"x": [1, 2]})
    frame["y"] = pd.array([2**53 + 1, None], dtype="UInt64")
    assert frame["y"].to_list() == [2**53 + 1, volas.NA]


def test_plain_pandas_object_series_can_supply_string_values():
    frame = volas.DataFrame({"x": pd.Series(["a"], dtype=object)})
    assert frame["x"].to_list() == ["a"]


def test_datetime_like_input_without_a_numpy_base_dtype_raises_type_error():
    from types import SimpleNamespace

    class DateArrayLike:
        dtype = SimpleNamespace(kind="M")
        ndim = 1

        def __len__(self):
            return 1

    with pytest.raises(TypeError, match="column values"):
        volas.DataFrame({"x": DateArrayLike()})


def test_pandas_extension_declared_allocation_is_checked_as_a_column():
    import sys

    class OversizedStringArray(pd.arrays.StringArray):
        def __len__(self):
            return sys.maxsize // 4

    data = OversizedStringArray(np.array(["a"], dtype=object))
    with pytest.raises(MemoryError, match="cannot reserve .*column values"):
        volas.DataFrame({"x": data})


def test_an_arrow_table_cannot_be_imported_as_a_series():
    pa = pytest.importorskip("pyarrow")
    with pytest.raises(TypeError, match="__arrow_c_array__"):
        volas.Series.from_arrow(pa.table({"x": [1]}))


def test_series_import_diagnoses_a_missing_array_protocol_without_pyarrow(monkeypatch):
    import sys

    monkeypatch.delitem(sys.modules, "pyarrow", raising=False)
    with pytest.raises(TypeError, match="__arrow_c_array__"):
        volas.Series.from_arrow([1])
