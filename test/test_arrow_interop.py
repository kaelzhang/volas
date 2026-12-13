"""Arrow C-Data / C-Stream interop, DLPack export, NumPy export, and the NA guard.

The zero-copy guarantees are proven at the Rust level (`volas-arrow`); here we check
the Python surface: the Arrow PyCapsule protocols, `from_arrow` / `to_arrow`, DLPack
(`__dlpack__` versioned read-only / copy / device validation), `to_numpy(na_value=...)`,
and the pandas-aligned raise on an integer cast of NA.
"""

from datetime import date
from decimal import Decimal
import re

import numpy as np
import pandas as pd
import pytest

import volas

pa = pytest.importorskip("pyarrow")


def s(values, dtype=None):
    """A single-column Series helper."""
    df = volas.DataFrame({"c": values})
    col = df["c"]
    return col.astype(dtype) if dtype else col


# --- integer cast of missing values must raise (pandas-aligned) ---------------

def test_to_numpy_int_dtype_on_na_raises():
    with pytest.raises(TypeError, match="missing"):
        s([1, None, 3]).to_numpy(dtype="int64")


def test_to_numpy_float_nan_to_int_raises():
    with pytest.raises(ValueError, match="NaN is not exactly representable as int64"):
        s([1.0, float("nan")]).to_numpy(dtype="int64")


def test_to_numpy_dense_int_and_float_cast_still_work():
    assert s([1, 2, 3]).to_numpy(dtype="int64").dtype == np.int64
    assert s([1, None, 3]).to_numpy(dtype="float64")[1] != s([1, None, 3]).to_numpy(dtype="float64")[1]  # NaN


def test_array_protocol_dtype_honours_the_int_na_guard():
    # np.asarray(series, dtype=...) routes through __array__
    assert np.asarray(s([1, 2, 3]), dtype="int64").dtype == np.int64
    with pytest.raises(TypeError, match="missing"):
        np.asarray(s([1, None, 3]), dtype="int64")


def test_frame_to_numpy_int_on_na_requires_a_filler():
    with pytest.raises(TypeError, match="missing"):
        volas.DataFrame({"a": [1, None], "b": [2, 3]}).to_numpy(dtype="int64")
    dt = volas.DataFrame({"t": pd.to_datetime(["2020-01-01", "NaT"])})
    with pytest.raises(TypeError, match="missing"):
        dt.to_numpy(dtype="int64")
    sentinel = np.iinfo(np.int64).min
    out = dt.to_numpy(dtype="int64", na_value=sentinel).ravel()
    assert out.tolist() == [1577836800_000000000, sentinel]


# --- to_numpy(na_value=...) : the pandas-standard NA fill ---------------------

def test_na_value_with_int_dtype_keeps_dtype_and_fills():
    out = s([1, None, 3]).to_numpy(dtype="int64", na_value=0)
    assert out.dtype == np.int64
    assert out.tolist() == [1, 0, 3]


def test_na_value_default_dtype_keeps_native_integer():
    out = s([1, None, 3]).to_numpy(na_value=-1)
    assert out.dtype == np.int64
    assert out.tolist() == [1, -1, 3]


def test_na_value_preserves_large_int_exactly():
    # the native (non-float-funnel) path keeps a value past 2**53 exact under na_value
    out = s([2**53 + 1, None]).to_numpy(dtype="int64", na_value=0)
    assert out[0] == 2**53 + 1


@pytest.mark.parametrize(
    "values,dtype,na_value,want",
    [
        ([1.5, None], None, 0.0, [1.5, 0.0]),                # float NA filled
        (["a", None, "c"], None, "X", ["a", "X", "c"]),        # str object array filled
        ([1, None, 3], "int32", 9, [1, 9, 3]),                 # narrow int dtype
    ],
)
def test_na_value_across_dtypes(values, dtype, na_value, want):
    out = s(values, dtype).to_numpy(na_value=na_value)
    assert list(out) == want


def test_na_value_no_missing_is_a_plain_export():
    out = s([1, 2, 3]).to_numpy(dtype="int64", na_value=0)
    assert out.dtype == np.int64 and out.tolist() == [1, 2, 3]


def test_frame_na_value_fills_int_and_default():
    df = volas.DataFrame({"a": [1, None, 3], "b": [4, 5, 6]})
    assert df.to_numpy(dtype="int64", na_value=0).tolist() == [[1, 4], [0, 5], [3, 6]]
    out = df.to_numpy(na_value=-1)
    assert out.dtype == np.int64
    assert out.tolist() == [[1, 4], [-1, 5], [3, 6]]


def test_to_numpy_no_longer_accepts_masked():
    with pytest.raises(TypeError):
        s([1, 2, 3]).to_numpy(masked=True)


@pytest.mark.parametrize("dtype", [pa.float32(), pa.float64()])
def test_float_arrow_and_masked_numpy_keep_na_and_nan_separate(dtype):
    source = pa.array([1.5, None, float("nan")], type=dtype)
    series = volas.Series.from_arrow(source)
    masked = series.to_masked_array()
    assert masked.dtype.itemsize * 8 == dtype.bit_width
    assert masked.mask.tolist() == [False, True, False]
    assert np.isnan(masked.data[2])
    result = series.to_arrow()
    assert result.type == dtype and result.null_count == 1
    assert result[1].as_py() is None and np.isnan(result[2].as_py())


# --- Series Arrow PyCapsule protocol ------------------------------------------

def test_series_arrow_roundtrip_and_names():
    src = pa.array([10, 20, 30], type=pa.int64())
    out = volas.Series.from_arrow(src, name="x")
    assert out.to_list() == [10, 20, 30]
    assert pa.array(out).to_pylist() == [10, 20, 30]
    assert volas.Series.from_arrow(src).to_arrow().to_pylist() == [10, 20, 30]


def test_series_arrow_nullable_and_string_roundtrip():
    assert volas.Series.from_arrow(pa.array([1, None, 3])).to_list() == [1, volas.NA, 3]
    assert volas.Series.from_arrow(pa.array(["a", None, "c"])).to_list() == ["a", volas.NA, "c"]
    assert volas.Series.from_arrow(pa.array([1.5, None])).to_list()[0] == 1.5


def test_series_arrow_schema_capsule():
    cap = volas.DataFrame({"a": [1, 2]})["a"].__arrow_c_schema__()
    assert "arrow_schema" in repr(cap)


def test_series_zero_copy_through_import_export():
    src = pa.array([7, 8, 9, 10], type=pa.int64())
    reexport = pa.array(volas.Series.from_arrow(src))
    assert src.buffers()[1].address == reexport.buffers()[1].address


@pytest.mark.parametrize("dtype", [pa.float32(), pa.float64()])
def test_dense_float_capsule_keeps_the_sliced_values_alive(dtype):
    src = pa.array([1.5, 2.5, 3.5, 4.5], type=dtype).slice(1, 2)
    address = src.buffers()[1].address + dtype.bit_width // 8
    borrowed = volas.Series.from_arrow(src)
    snapshot = volas.Series.from_arrow(src, copy=True)
    del src
    assert pa.array(borrowed).buffers()[1].address == address
    assert pa.array(snapshot).buffers()[1].address != address
    assert borrowed.to_list() == snapshot.to_list() == [2.5, 3.5]


# --- DataFrame Arrow C-Stream protocol ----------------------------------------

def test_frame_arrow_roundtrip():
    df = volas.DataFrame({"i": [1, 2, 3], "s": ["a", "b", "c"], "f": [1.5, 2.5, 3.5]})
    tbl = pa.table(df)
    assert tbl.column_names == ["i", "s", "f"]
    back = volas.DataFrame.from_arrow(tbl)
    assert back["i"].to_list() == [1, 2, 3]
    assert back["s"].to_list() == ["a", "b", "c"]
    assert df.to_arrow().num_rows == 3


# --- requested_schema (Arrow PyCapsule Interface, "Schema Requests") -----------
# A request the data can be represented in is served best-effort by the native
# types; one that is incompatible with the data raises.

INCOMPATIBLE = "incompatible Arrow requested_schema"


@pytest.mark.parametrize("direct", [False, True], ids=["pyarrow", "capsule"])
@pytest.mark.parametrize(
    "values, dtype, reason",
    [
        ([1.5, 2.5], pa.binary(8), "float64.*cannot cast to FixedSizeBinary"),
        ([1.5, 2.5], pa.string(), "float64.*cannot cast to Utf8"),
        ([1.5, 2.5], pa.decimal32(9, 2), "float64.*cannot cast to the format"),
        ([1.5, 2.5], pa.struct([("a", pa.float64()), ("b", pa.float64())]), "float64.*cannot cast to the nested format"),
        ([1.5, 2.5], pa.list_(pa.float64()), "float64.*cannot cast to the nested format"),
        ([1.5, 2.5], pa.dictionary(pa.int8(), pa.list_(pa.float64())), "float64.*cannot cast to the nested format"),
        ([True, False], pa.int8(), "bool.*cannot cast to Int8"),
        (["a", "b"], pa.float64(), "str.*cannot cast to Float64"),
        ([1, 2], pa.dictionary(pa.int8(), pa.string()), "int64.*cannot cast to Dictionary"),
    ],
    ids=["binary", "string", "unreadable", "struct", "list", "dictionary-of-list", "bool-int", "str-float", "int-dict-str"],
)
def test_series_arrow_rejects_incompatible_requested_schema(direct, values, dtype, reason):
    series = s(values)
    with pytest.raises(volas.errors.DTypeError, match=f"{INCOMPATIBLE}: the series \\({reason}") as exc:
        if direct:
            series.__arrow_c_array__(dtype.__arrow_c_schema__())
        else:
            pa.array(series, type=dtype)
    assert isinstance(exc.value, TypeError)
    assert isinstance(exc.value, volas.errors.VolasError)
    assert "Schema error:" not in str(exc.value)


def test_datetime_series_arrow_rejects_a_non_timestamp_request():
    series = volas.DataFrame({"t": pd.to_datetime(["2024-01-01", "2024-01-02"])})["t"]
    with pytest.raises(volas.errors.DTypeError, match=INCOMPATIBLE + r".*datetime64\[ns\].*cannot cast to Int64") as exc:
        pa.array(series, type=pa.int64())
    assert isinstance(exc.value, TypeError)
    assert isinstance(exc.value, volas.errors.VolasError)
    assert "Schema error:" not in str(exc.value)
    native = pa.Array._import_from_c_capsule(*series.__arrow_c_array__(pa.timestamp("us").__arrow_c_schema__()))
    assert native.type == pa.timestamp("ns", tz="UTC")


@pytest.mark.parametrize("direct", [False, True], ids=["pyarrow", "capsule"])
@pytest.mark.parametrize(
    "fields, reason",
    [
        ([("a", pa.int64())], "field count 1 differs from the frame's 2 columns"),
        ([("a", pa.int64()), ("b", pa.float64()), ("c", pa.int64())], "field count 3 differs"),
        ([("a", pa.int64()), ("c", pa.float64())], "field name \"c\" at position 1 differs from the column \"b\""),
        ([("b", pa.float64()), ("a", pa.int64())], "field name \"b\" at position 0"),
        ([("a", pa.int64()), ("b", pa.binary(8))], "column \"b\" \\(float64\\) cannot cast to FixedSizeBinary"),
        ([("a", pa.int64()), ("b", pa.list_(pa.float64()))], "column \"b\" \\(float64\\) cannot cast to the nested"),
    ],
    ids=["missing", "extra", "renamed", "reordered", "uncastable-type", "nested-type"],
)
def test_frame_arrow_rejects_incompatible_requested_schema(direct, fields, reason):
    df = volas.DataFrame({"a": [1, 2], "b": [1.5, 2.5]})
    schema = pa.schema(fields)
    with pytest.raises(volas.errors.DTypeError, match=f"{INCOMPATIBLE}: {reason}") as exc:
        if direct:
            df.__arrow_c_stream__(schema.__arrow_c_schema__())
        else:
            pa.table(df, schema=schema)
    assert isinstance(exc.value, TypeError)
    assert isinstance(exc.value, volas.errors.VolasError)
    assert "Schema error:" not in str(exc.value)


def test_frame_arrow_rejects_a_non_struct_requested_schema():
    df = volas.DataFrame({"a": [1, 2]})
    with pytest.raises(volas.errors.DTypeError, match=INCOMPATIBLE + ': a frame exports a struct of its columns, not the format "l"') as exc:
        df.__arrow_c_stream__(pa.int64().__arrow_c_schema__())
    assert isinstance(exc.value, TypeError)
    assert isinstance(exc.value, volas.errors.VolasError)
    assert "Schema error:" not in str(exc.value)


def test_arrow_requested_schema_must_be_a_schema_capsule():
    series, df = s([1, 2]), volas.DataFrame({"a": [1, 2]})
    with pytest.raises(TypeError):
        series.__arrow_c_array__(pa.int64())
    with pytest.raises(TypeError):
        df.__arrow_c_stream__(pa.schema([("a", pa.int64())]))
    array_capsule = pa.array([1, 2]).__arrow_c_array__()[1]
    with pytest.raises(ValueError, match="expected an Arrow 'arrow_schema' capsule"):
        series.__arrow_c_array__(array_capsule)


@pytest.mark.parametrize(
    "values, dtype, native",
    [
        ([1, 2], pa.int32(), pa.int64()),
        ([1, 2], pa.float64(), pa.int64()),
        ([1.5, 2.5], pa.float32(), pa.float64()),
        ([1.5, 2.5], pa.decimal128(9, 2), pa.float64()),
        ([True, False], pa.bool_(), pa.bool_()),
        (["a", None, "b"], pa.string(), pa.large_string()),
        (["a", None, "b"], pa.string_view(), pa.large_string()),
        (["a", None, "b"], pa.dictionary(pa.int8(), pa.string()), pa.large_string()),
    ],
    ids=["int32", "int-float", "float32", "decimal", "bool", "string", "string-view", "dict-string"],
)
def test_compatible_series_arrow_schema_keeps_native_capsule(values, dtype, native):
    series = s(values)
    cap = dtype.__arrow_c_schema__()
    exported = pa.Array._import_from_c_capsule(*series.__arrow_c_array__(cap))
    assert exported.equals(pa.array(values, type=native))
    # The consumer casts the native export (pyarrow 24's own `pa.array(obj, type=)`
    # cast step calls `array.cast`, a function, instead of the imported array's).
    assert exported.cast(dtype).equals(pa.array(values, type=native).cast(dtype))


def test_dictionary_of_numbers_is_a_compatible_series_request():
    # A representation of the same values (pyarrow itself cannot cast to it).
    request = pa.dictionary(pa.int16(), pa.float64()).__arrow_c_schema__()
    exported = pa.Array._import_from_c_capsule(*s([1.5, 2.5]).__arrow_c_array__(request))
    assert exported.equals(pa.array([1.5, 2.5]))


def test_compatible_frame_arrow_schema_keeps_native_capsule():
    df = volas.DataFrame({"a": [1, 2], "b": [1.5, 2.5]})
    schema = pa.schema([("a", pa.int32()), ("b", pa.float32())], metadata={"source": "caller"})
    cap = schema.__arrow_c_schema__()
    for _ in range(2):  # the producer only borrows the request capsule
        native = pa.RecordBatchReader._import_from_c_capsule(df.__arrow_c_stream__(cap)).read_all()
        assert native.equals(pa.table(df), check_metadata=True)
    converted = pa.table(df, schema=schema)
    assert converted.schema.equals(schema, check_metadata=True)
    assert converted.to_pydict() == {"a": [1, 2], "b": [1.5, 2.5]}


def test_empty_frame_accepts_empty_arrow_requested_schema():
    df = volas.DataFrame({}, index=[0, 1])
    assert pa.table(df, schema=pa.schema([])).num_rows == 2


@pytest.mark.parametrize("values,dtype,expected", [
    ([True, volas.NA], "bool", [True, None]),
    ([1.0, None], "float64", [1.0, None]),
])
def test_arrow_stream_aliases_share_the_exported_buffers(values, dtype, expected):
    series = s(values, dtype=dtype)
    frame = volas.DataFrame({"price": series, "alias": series})

    table = frame.to_arrow()
    first, second = table["price"].chunk(0), table["alias"].chunk(0)
    assert first.to_pylist() == second.to_pylist() == expected
    assert [buffer.address for buffer in first.buffers()] == [buffer.address for buffer in second.buffers()]


def test_frame_from_multi_chunk_table():
    chunked = pa.table({"v": pa.chunked_array([[1, 2], [3, 4]])})
    assert volas.DataFrame.from_arrow(chunked)["v"].to_list() == [1, 2, 3, 4]


def test_frame_arrow_nullable_roundtrip():
    df = volas.DataFrame({"a": [1, None, 3], "b": ["x", None, "z"]})
    back = volas.DataFrame.from_arrow(pa.table(df))
    assert back["a"].to_list() == [1, volas.NA, 3]
    assert back["b"].to_list() == ["x", volas.NA, "z"]


# --- DLPack zero-copy export --------------------------------------------------

@pytest.mark.parametrize(
    "values,dtype,want",
    [
        ([1.0, 2.0, 3.0], None, np.float64),
        ([1, 2, 3], None, np.int64),
        ([1, 2, 3], "float32", np.float32),
        ([1, 2, 3], "int32", np.int32),
        ([True, False, True], None, np.bool_),
    ],
)
def test_dlpack_dense_numeric_roundtrips(values, dtype, want):
    out = np.from_dlpack(s(values, dtype))
    assert out.dtype == want
    assert out.tolist() == values


def test_dlpack_device_is_cpu():
    assert s([1.0, 2.0]).__dlpack_device__() == (1, 0)


def test_dlpack_is_zero_copy():
    src = pa.array([5, 6, 7, 8], type=pa.int64())
    series = volas.Series.from_arrow(src)
    arr = np.from_dlpack(series)
    assert arr.ctypes.data == pa.array(series).buffers()[1].address


def test_dlpack_unconsumed_capsule_frees_cleanly():
    # creating and dropping the capsule without a consumer must run the deleter
    for _ in range(200):
        cap = s([1.0, 2.0, 3.0]).__dlpack__()
        del cap


@pytest.mark.parametrize(
    "series",
    [
        s([1, None, 3]),                       # int + NA: no DLPack null mask
        s(["a", "b"]),                         # str: no DLPack dtype
        volas.DataFrame({"t": pd.to_datetime(["2020-01-01", "NaT"])})["t"],  # datetime
    ],
)
def test_dlpack_rejects_unsupported(series):
    # "cannot export to DLPack" is a BufferError per the Array API (matching the
    # device/stream rejections), not a ValueError.
    with pytest.raises(BufferError):
        series.__dlpack__()
    # float NaN, by contrast, is an in-band value and exports fine
    np.from_dlpack(s([1.5, float("nan"), 2.5]))


# --- error paths --------------------------------------------------------------

def test_from_arrow_rejects_unsupported_type():
    # a duration column has no volas column type (date32 / decimal / narrow ints ARE
    # supported now)
    with pytest.raises(TypeError, match='unsupported Arrow column format'):
        volas.Series.from_arrow(pa.array([1, 2], type=pa.duration("s")))


@pytest.mark.parametrize("dtype, c_format", [
    (pa.binary(64), "w:64"),
    (pa.list_(pa.int64(), 64), "+w:64"),
    (pa.decimal64(12, 2), "d:12,2,64"),
])
def test_series_from_arrow_names_unsupported_c_format(dtype, c_format):
    with pytest.raises(TypeError, match=re.escape(f'unsupported Arrow column format "{c_format}"')):
        volas.Series.from_arrow(pa.array([], type=dtype))


def test_frame_from_arrow_rejects_unsupported_c_format_before_reading_batches():
    schema = pa.schema([("price", pa.float64()), ("payload", pa.binary(64))])
    requested = []

    def batches():
        requested.append(True)
        yield pa.RecordBatch.from_arrays(
            [pa.array([1.0]), pa.array([b"x" * 64], type=pa.binary(64))], schema=schema,
        )

    reader = pa.RecordBatchReader.from_batches(schema, batches())
    with pytest.raises(TypeError, match='unsupported Arrow column format "w:64"'):
        volas.DataFrame.from_arrow(reader)
    assert not requested


def test_from_arrow_extended_types():
    # decimal -> f64 (lossy), narrow/unsigned int -> int64, date32 -> ns datetime
    assert volas.Series.from_arrow(
        pa.array([Decimal("1.50"), None], type=pa.decimal128(18, 2))
    ).to_list()[0] == 1.5
    assert volas.Series.from_arrow(pa.array([1, 2], type=pa.uint32())).to_list() == [1, 2]
    assert volas.Series.from_arrow(pa.array([1, 2], type=pa.int16())).to_list() == [1, 2]
    d = volas.Series.from_arrow(pa.array([date(2020, 1, 2), None], type=pa.date32())).to_list()
    assert d[1] is volas.NA


def test_from_arrow_dictionary_and_decimal256():
    # categorical (dictionary-encoded) strings — how parquet / pandas `category` arrive
    d = pa.array(["AAPL", "MSFT", "AAPL"]).dictionary_encode()
    assert volas.Series.from_arrow(d).to_list() == ["AAPL", "MSFT", "AAPL"]
    # 256-bit decimal -> f64 (lossy), like decimal128
    dec = pa.array([Decimal("1.50"), None], type=pa.decimal256(20, 2))
    assert volas.Series.from_arrow(dec).to_list()[0] == 1.5


def test_from_arrow_string_view_and_null():
    # canonical data defaults string columns to string_view — DataFrame.from_arrow must
    # take it directly (no manual cast(pa.string()) workaround).
    tbl = pa.table({"symbol": pa.array(["AAPL", None, "MSFT"], type=pa.string_view())})
    assert volas.DataFrame.from_arrow(tbl)["symbol"].to_list() == ["AAPL", volas.NA, "MSFT"]
    # a typeless all-null column imports as an all-NA column (length preserved)
    n = volas.Series.from_arrow(pa.array([None, None, None], type=pa.null()))
    assert len(n) == 3 and all(v is volas.NA or v != v for v in n.to_list())


def test_from_arrow_rejects_wrong_capsule():
    class Bogus:
        def __arrow_c_array__(self, requested_schema=None):
            # a tuple of non-capsules / wrong names
            cap = volas.DataFrame({"a": [1]})["a"].__arrow_c_schema__()
            return (cap, cap)  # both "arrow_schema" — the array slot name is wrong

    with pytest.raises((ValueError, TypeError)):
        volas.Series.from_arrow(Bogus())


# --- __array__ copy semantics (numpy 2.0) + DLPack protocol (versioned/read-only) ---

def test_array_protocol_copy_false_raises():
    # numpy 2.0: copy=False means "must not copy"; to_numpy always copies, so raise.
    s = volas.DataFrame({"a": [1.0, 2.0, 3.0]})["a"]
    with pytest.raises(ValueError):
        np.array(s, copy=False)
    assert np.asarray(s).tolist() == [1.0, 2.0, 3.0]
    assert np.array(s, copy=True).tolist() == [1.0, 2.0, 3.0]


def test_dlpack_default_view_is_read_only():
    # the borrowed view is exported read-only (versioned DLPack flag) so a consumer
    # cannot write through it into volas's buffer and bypass copy-on-write.
    s = volas.DataFrame({"a": [1.0, 2.0, 3.0]})["a"]
    arr = np.from_dlpack(s)
    assert not arr.flags.writeable


def test_dlpack_copy_true_is_independent_and_writable():
    s = volas.DataFrame({"a": [1.0, 2.0, 3.0]})["a"]
    arr = np.from_dlpack(s, copy=True)
    assert arr.flags.writeable
    arr[0] = 999.0
    assert s.to_list()[0] == 1.0  # the frame is untouched (copy was independent)


def test_dlpack_rejects_non_cpu_device_and_stream():
    s = volas.DataFrame({"a": [1.0, 2.0]})["a"]
    with pytest.raises(BufferError):
        s.__dlpack__(dl_device=(2, 0))  # a non-CPU device cannot be honored
    with pytest.raises(BufferError):
        s.__dlpack__(stream=5)  # a CPU export takes no stream


def test_dlpack_unversioned_borrow_is_copied_not_an_alias():
    # A pre-1.0 (unversioned) DLPack consumer cannot be handed a read-only flag, so a
    # zero-copy borrow would alias volas's buffer (and a writing consumer would bypass
    # copy-on-write). The unversioned path must therefore hand back an independent copy —
    # observable here as a *different data pointer* from the versioned zero-copy borrow.
    sv = volas.DataFrame({"a": [1.0, 2.0, 3.0]})["a"]

    class OldConsumer:  # ignores max_version → forces the legacy "dltensor" capsule
        def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
            return sv.__dlpack__()

        def __dlpack_device__(self):
            return sv.__dlpack_device__()

    borrowed = np.from_dlpack(sv)  # modern numpy → versioned, zero-copy view of the buffer
    copied = np.from_dlpack(OldConsumer())  # unversioned → forced independent copy
    assert copied.ctypes.data != borrowed.ctypes.data  # distinct memory: it was copied
    assert copied.tolist() == [1.0, 2.0, 3.0]  # with the same values


def test_dlpack_unversioned_copy_false_is_refused():
    sv = volas.DataFrame({"a": [1.0, 2.0]})["a"]
    with pytest.raises(BufferError):
        sv.__dlpack__(copy=False)  # no max_version → cannot serve a safe zero-copy borrow


# --- low-level versioned-capsule inspection (flags + empty data pointer) -------

import ctypes  # noqa: E402


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLVersion(ctypes.Structure):
    _fields_ = [("major", ctypes.c_int32), ("minor", ctypes.c_int32)]


class _DLManagedTensorVersioned(ctypes.Structure):
    _fields_ = [
        ("version", _DLVersion),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
        ("flags", ctypes.c_uint64),
        ("dl_tensor", _DLTensor),
    ]


_FLAG_READ_ONLY = 1 << 0
_FLAG_IS_COPIED = 1 << 1


def _versioned_tensor(capsule):
    # read (without consuming) the versioned managed tensor the capsule wraps
    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype = ctypes.c_void_p
    get.argtypes = [ctypes.py_object, ctypes.c_char_p]
    ptr = get(capsule, b"dltensor_versioned")
    return _DLManagedTensorVersioned.from_address(ptr)


def test_dlpack_versioned_flags_distinguish_borrow_and_copy():
    sv = volas.DataFrame({"a": [1.0, 2.0, 3.0]})["a"]
    borrow = sv.__dlpack__(max_version=(1, 0))
    t = _versioned_tensor(borrow)
    assert t.flags & _FLAG_READ_ONLY and not (t.flags & _FLAG_IS_COPIED)
    copied = sv.__dlpack__(max_version=(1, 0), copy=True)
    t2 = _versioned_tensor(copied)
    assert (t2.flags & _FLAG_IS_COPIED) and not (t2.flags & _FLAG_READ_ONLY)


def test_dlpack_empty_column_has_null_data_pointer():
    empty = volas.DataFrame({"a": [1.0]})["a"].iloc[1:1]  # a size-0 float column
    cap = empty.__dlpack__(max_version=(1, 0))
    t = _versioned_tensor(cap)
    assert not t.dl_tensor.data  # size-0 → NULL data pointer (ctypes reads NULL as None/0)


# --- malformed / null-garbage string buffers are rejected or normalized at import ---

def _large_str(offsets, data, validity=None):
    """A LargeUtf8 array straight from raw buffers (pyarrow's basic validation only)."""
    return pa.Array.from_buffers(
        pa.large_string(),
        len(offsets) - 1,
        [validity, pa.py_buffer(np.array(offsets, dtype=np.int64).tobytes()), pa.py_buffer(data)],
    )


def _utf8(offsets, data):
    return pa.Array.from_buffers(
        pa.string(),
        len(offsets) - 1,
        [None, pa.py_buffer(np.array(offsets, dtype=np.int32).tobytes()), pa.py_buffer(data)],
    )


@pytest.mark.parametrize(
    "arr",
    [
        _large_str([0, 3, 1, 3], b"abc"),  # non-monotonic offsets (a reversed span)
        _large_str([0, 2], b"\xff\xfe"),  # invalid UTF-8 in a valid slot
        _large_str([0, 1, 2], b"\xc3\xa9"),  # an offset splitting a UTF-8 character
        _utf8([0, 1 << 30, 3], b"abc"),  # an offset far past the data buffer
    ],
    ids=["non-monotonic", "bad-utf8", "split-char", "out-of-range"],
)
def test_malformed_arrow_strings_raise_value_error_on_every_import_path(arr):
    with pytest.raises(ValueError, match="invalid string buffer"):
        volas.Series.from_arrow(arr)
    with pytest.raises(ValueError, match="invalid string buffer"):
        volas.DataFrame.from_arrow(pa.table({"a": arr}))


class _Capsules:
    """Replays one fixed `__arrow_c_array__` capsule pair."""

    def __init__(self, pair):
        self.pair = pair

    def __arrow_c_array__(self, requested_schema=None):
        return self.pair


@pytest.mark.parametrize("first_consumer", ["pyarrow", "volas"])
def test_an_already_consumed_capsule_pair_raises(first_consumer):
    pair = volas.DataFrame({"x": [11, 22]})["x"].__arrow_c_array__()
    if first_consumer == "pyarrow":
        pa.Array._import_from_c_capsule(*pair)  # moves the array, releases the schema
    else:
        assert volas.Series.from_arrow(_Capsules(pair)).to_list() == [11, 22]
    with pytest.raises(ValueError, match="released"):
        volas.Series.from_arrow(_Capsules(pair))


def test_an_already_consumed_stream_capsule_raises():
    capsule = pa.table({"x": [1, 2]}).__arrow_c_stream__()

    class Stream:
        def __arrow_c_stream__(self, requested_schema=None):
            return capsule

    assert volas.DataFrame.from_arrow(Stream())["x"].to_list() == [1, 2]
    with pytest.raises(ValueError, match="released"):
        volas.DataFrame.from_arrow(Stream())


@pytest.mark.parametrize("t", [pa.string(), pa.large_string()], ids=["utf8", "large_utf8"])
def test_a_zero_length_string_slice_imports_empty(t):
    # valid Arrow: a zero-length slice keeps its parent's offset position
    arr = pa.array(["aa", "bbb"], t).slice(1, 0)
    assert volas.Series.from_arrow(arr).to_list() == []
    assert volas.DataFrame.from_arrow(pa.table({"a": arr})).shape == (0, 1)
    table = pa.Table.from_batches([
        pa.record_batch({"a": arr}), pa.record_batch({"a": pa.array(["c"], t)})])
    assert volas.DataFrame.from_arrow(table)["a"].to_list() == ["c"]


def test_a_column_name_with_nul_raises_at_export():
    df = volas.DataFrame({"a\x00b": [1]})
    with pytest.raises(ValueError, match="NUL"):
        df.to_arrow()
    with pytest.raises(ValueError, match="NUL"):
        df.__arrow_c_stream__()


def test_a_failing_stream_without_an_error_message_raises():
    import ctypes as C

    class S(C.Structure):
        pass

    GS = C.CFUNCTYPE(C.c_int, C.POINTER(S), C.c_void_p)
    GE = C.CFUNCTYPE(C.c_void_p, C.POINTER(S))
    RL = C.CFUNCTYPE(None, C.POINTER(S))
    S._fields_ = [("get_schema", GS), ("get_next", GS), ("get_last_error", GE),
                  ("release", RL), ("private_data", C.c_void_p)]
    batch = pa.record_batch({"x": pa.array([1, 2], pa.int64())})
    calls = []

    @GS
    def get_schema(s, out):
        batch.schema._export_to_c(out)
        return 0

    @GS
    def get_next(s, out):
        calls.append(1)
        if len(calls) == 1:
            batch._export_to_c(out)
            return 0
        return 5  # EIO, with no error message

    @GE
    def get_last_error(s):
        return None

    @RL
    def release(s):
        s.contents.release = RL()

    stream = S(get_schema, get_next, get_last_error, release, None)
    new = C.pythonapi.PyCapsule_New
    new.restype, new.argtypes = C.py_object, [C.c_void_p, C.c_char_p, C.c_void_p]

    class Producer:
        def __arrow_c_stream__(self, requested_schema=None):
            return new(C.addressof(stream), b"arrow_array_stream", None)

    with pytest.raises(ValueError, match="code 5"):
        volas.DataFrame.from_arrow(Producer())


@pytest.mark.parametrize("target", ["offsets", "data"])
def test_imported_strings_do_not_see_later_producer_writes(target):
    # A string column is copied at import: the producer rewriting its buffers
    # afterwards (here past the data end / into invalid UTF-8) cannot reach it.
    import struct
    data, offsets = bytearray(b"ab"), bytearray(struct.pack("<qqq", 0, 1, 2))
    arr = pa.Array.from_buffers(
        pa.large_string(), 2, [None, pa.py_buffer(offsets), pa.py_buffer(data)])
    arr.validate(full=True)
    s = volas.Series.from_arrow(arr)
    if target == "offsets":
        offsets[16:24] = struct.pack("<q", 1 << 40)
    else:
        data[0] = 0xFF
    assert s.to_list() == ["a", "b"]
    assert s.max() == "b"


def test_valid_arrow_null_slot_with_non_utf8_payload_imports_as_na():
    # Arrow leaves a null slot's bytes unspecified: this array passes pyarrow's FULL
    # validation, so it must import — the null's payload is never decoded as text.
    arr = _large_str([0, 2, 3], b"\xff\xfea", validity=pa.py_buffer(bytes([0b10])))
    arr.validate(full=True)
    s = volas.Series.from_arrow(arr)
    assert s.to_list() == [volas.NA, "a"]
    assert s.head(1).to_list() == [volas.NA]
    assert s.tail(1).to_list() == ["a"]
    df = volas.DataFrame.from_arrow(pa.table({"a": arr}))
    assert df["a"].to_list() == [volas.NA, "a"]
    assert df.equals(df.copy())


# --- a foreign C-Data array's buffers are admitted before arrow-rs reads them ---

import struct  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402


class _CSchema(ctypes.Structure):
    pass


class _CArray(ctypes.Structure):
    pass


_RELEASE_SCHEMA = ctypes.CFUNCTYPE(None, ctypes.POINTER(_CSchema))
_RELEASE_ARRAY = ctypes.CFUNCTYPE(None, ctypes.POINTER(_CArray))
_CSchema._fields_ = [
    ("format", ctypes.c_char_p), ("name", ctypes.c_char_p), ("metadata", ctypes.c_char_p),
    ("flags", ctypes.c_int64), ("n_children", ctypes.c_int64), ("children", ctypes.c_void_p),
    ("dictionary", ctypes.c_void_p), ("release", _RELEASE_SCHEMA), ("private_data", ctypes.c_void_p),
]
_CArray._fields_ = [
    ("length", ctypes.c_int64), ("null_count", ctypes.c_int64), ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64), ("n_children", ctypes.c_int64), ("buffers", ctypes.c_void_p),
    ("children", ctypes.c_void_p), ("dictionary", ctypes.c_void_p), ("release", _RELEASE_ARRAY),
    ("private_data", ctypes.c_void_p),
]


@_RELEASE_SCHEMA
def _release_schema(schema):
    schema.contents.release = _RELEASE_SCHEMA()


@_RELEASE_ARRAY
def _release_array(array):
    array.contents.release = _RELEASE_ARRAY()


_TEXT = b"abcdefghijklmnopqrstuvwxyz"


class _RawArrow:
    """A C-Data pair over raw buffers, laid out as a (possibly faulty) producer fills it.

    Each buffer is `None` (a null pointer) or `(bytes, shift)`: the bytes placed `shift`
    bytes past a 64-byte boundary.
    """

    def __init__(self, fmt, length, buffers, offset=0):
        self._keep = []
        pointers = [None if b is None else self._place(*b) for b in buffers]
        self._pointers = (ctypes.c_void_p * max(len(pointers), 1))(*pointers)
        self.schema = _CSchema(fmt, b"x", None, 2, 0, None, None, _release_schema, None)
        self.array = _CArray(length, 0, offset, len(pointers), 0, ctypes.addressof(self._pointers),
                             None, None, _release_array, None)

    def _place(self, data, shift):
        raw = ctypes.create_string_buffer(len(data) + 64 + shift)
        address = (ctypes.addressof(raw) + 63) // 64 * 64 + shift
        ctypes.memmove(address, data, len(data))
        self._keep.append(raw)
        return address

    def __arrow_c_array__(self, requested_schema=None):
        new = ctypes.pythonapi.PyCapsule_New
        new.restype, new.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
        return (new(ctypes.addressof(self.schema), b"arrow_schema", None),
                new(ctypes.addressof(self.array), b"arrow_array", None))


def _view(length, index=0, offset=0, prefix=None):
    """A non-inline string view (length > 12) into data buffer `index` at `offset`."""
    return struct.pack("<i4sii", length, _TEXT[offset:offset + 4] if prefix is None else prefix, index, offset)


def _inline(text):
    """An inline string view (length <= 12)."""
    return struct.pack("<i12s", len(text), text)


def _string_view(views, sizes=(len(_TEXT),), sizes_shift=0, views_shift=0, data=(_TEXT,)):
    """A `vu` array: validity, views, the data buffers, then their declared sizes."""
    sizes = (struct.pack(f"<{len(sizes)}q", *sizes), sizes_shift)
    return _RawArrow(b"vu", len(views),
                     [None, (b"".join(views), views_shift), *((d, 0) for d in data), sizes])


def _strings(fmt, offsets, shift=0, data=b"abcde"):
    """A `u` / `U` array whose offsets buffer starts `shift` bytes past its alignment."""
    width = "<i4" if fmt == b"u" else "<i8"
    return _RawArrow(fmt, len(offsets) - 1, [None, (np.array(offsets, dtype=width).tobytes(), shift),
                                             (data, 0)])


@pytest.mark.parametrize("array, message", [
    (lambda: _string_view([_view(15)], sizes_shift=1), "sizes buffer is not aligned to 8 bytes"),
    (lambda: _string_view([_view(15)], sizes_shift=4), "sizes buffer is not aligned to 8 bytes"),
    (lambda: _string_view([_view(15)], sizes=(-1,)), "data buffer 0 has a size of -1"),
    (lambda: _string_view([_view(15)], sizes=(-(1 << 62),)), "data buffer 0 has a size of"),
    (lambda: _RawArrow(b"vu", 1, []), "a 'vu' array has at least 3 buffers, got 0"),
    (lambda: _RawArrow(b"vu", 1, [None]), "a 'vu' array has at least 3 buffers, got 1"),
    (lambda: _RawArrow(b"vu", 1, [None, (_inline(b"abc"), 0)]), "a 'vu' array has at least 3 buffers, got 2"),
    # bytes the producer holds past the array's data, behind a negative declared size
    (lambda: _string_view([_view(20, offset=26, prefix=b"SECR")], sizes=(-1,),
                          data=(_TEXT + b"SECRET-bytes-not-in-array",)), "data buffer 0 has a size of -1"),
    (lambda: _string_view([_view(15, index=1)]), "view 0 names data buffer 1 of 1"),
    (lambda: _string_view([_view(15, offset=20)]), r"view 0 \(20\.\.35\) is outside data buffer 0 of 26 bytes"),
    (lambda: _string_view([_view(15)], views_shift=4), "views buffer is not aligned to 8 bytes"),
    (lambda: _strings(b"u", [0, 3, 5], shift=1), "offsets buffer is not aligned to 4 bytes"),
    (lambda: _strings(b"U", [0, 3, 5], shift=4), "offsets buffer is not aligned to 8 bytes"),
    (lambda: _strings(b"u", [0, 3, -1]), r"the last offset \(-1\) is out of range"),
    (lambda: _strings(b"U", [-1]), r"the last offset \(-1\) is out of range"),
    (lambda: _RawArrow(b"u", 1, [None, (np.array([0, 3], dtype="<i4").tobytes(), 0), None]),
     "the values buffer is missing"),
    (lambda: _RawArrow(b"u", 1, [None, (b"\0" * 8, 0)]), "a 'u' array has 3 buffers, got 2"),
], ids=["vu-sizes-misaligned-1", "vu-sizes-misaligned-4", "vu-size-negative", "vu-size-huge-negative",
        "vu-0-buffers", "vu-1-buffer", "vu-2-buffers", "vu-negative-size-hides-bytes-past-the-data",
        "vu-view-buffer-index", "vu-view-past-declared-size",
        "vu-views-misaligned", "u-offsets-misaligned", "U-offsets-misaligned", "u-last-offset-negative",
        "U-empty-offset-negative", "u-values-missing", "u-2-buffers"])
def test_a_malformed_string_array_is_refused_before_arrow_reads_its_buffers(array, message):
    # arrow-rs's import reads a string array's last offset and a string view array's
    # buffer sizes before any check: volas admits them first (count, alignment, values)
    for copy in (False, True):
        with pytest.raises(ValueError, match=message):
            volas.Series.from_arrow(array(), copy=copy)


def test_a_well_formed_raw_string_array_still_imports():
    for views_shift in (0, 8):  # Arrow aligns views to 8 bytes
        assert volas.Series.from_arrow(_string_view([_view(15), _inline(b"abc")], views_shift=views_shift)).to_list() == [
            "abcdefghijklmno", "abc"]
    assert volas.Series.from_arrow(_RawArrow(b"vu", 0, [None, None, None])).to_list() == []
    assert volas.Series.from_arrow(_strings(b"u", [0, 3, 5])).to_list() == ["abc", "de"]
    assert volas.Series.from_arrow(_strings(b"U", [0, 3, 5])).to_list() == ["abc", "de"]


def _cyclic(where):
    """An `int32` column whose schema points back at itself: as its own dictionary's
    values, or as its own child."""
    array = _RawArrow(b"i", 1, [None, (np.array([0], dtype="<i4").tobytes(), 0)])
    me = ctypes.addressof(array.schema)
    if where == "dictionary":
        array.schema.dictionary = me
    else:
        array._children = (ctypes.c_void_p * 1)(me)
        array.schema.n_children, array.schema.children = 1, ctypes.addressof(array._children)
    return array


_CRASHING = {
    # the schema walk recursed through the cycle until the stack overflowed
    "schema-own-dictionary": "_cyclic('dictionary')",
    "schema-own-child": "_cyclic('child')",
    # a view far past the data buffer, behind a negative declared size: a wild read
    "vu-negative-size-view-far-away": "_string_view([_view(15, offset=1 << 30)], sizes=(-1,))",
    # variadic data buffers counted, but no sizes buffer to declare them
    "vu-sizes-missing": "_RawArrow(b'vu', 1, [None, (_view(15), 0), (_TEXT, 0), None])",
}


@pytest.mark.parametrize("case", sorted(_CRASHING))
def test_a_malformed_array_is_refused_in_a_fresh_process(case):
    # the unfixed import crashed (SIGSEGV) or read memory outside the array here, so
    # each case runs in its own process
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('arrow_interop', {__file__!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        f"array = eval({_CRASHING[case]!r}, vars(m))\n"
        "try:\n"
        "    print('imported', m.volas.Series.from_arrow(array).to_list())\n"
        "except ValueError as e:\n"
        "    print('ValueError', e)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, (done.returncode, done.stderr[-300:])
    assert done.stdout.startswith("ValueError") and "malformed Arrow" in done.stdout, done.stdout


def test_a_stream_batch_with_missing_columns_is_refused():
    # the batch's struct has fewer child arrays than the stream schema has fields:
    # arrow-rs asserts on it (a PanicException) unless it is refused first (the
    # producer's release then frees only the child arrays it still counts)
    class S(ctypes.Structure):
        pass

    get = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(S), ctypes.c_void_p)
    last_error = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.POINTER(S))
    release = ctypes.CFUNCTYPE(None, ctypes.POINTER(S))
    S._fields_ = [("get_schema", get), ("get_next", get), ("get_last_error", last_error),
                  ("release", release), ("private_data", ctypes.c_void_p)]
    batch = pa.record_batch({"x": pa.array([1, 2]), "y": pa.array([3, 4])})
    sent = []

    @get
    def get_schema(s, out):
        batch.schema._export_to_c(out)
        return 0

    @get
    def get_next(s, out):
        if sent:
            ctypes.memset(out, 0, ctypes.sizeof(_CArray))  # released: the end of the stream
            return 0
        sent.append(1)
        batch._export_to_c(out)
        _CArray.from_address(out).n_children = 1
        return 0

    @last_error
    def get_last_error(s):
        return None

    @release
    def release_stream(s):
        s.contents.release = release()

    stream = S(get_schema, get_next, get_last_error, release_stream, None)
    new = ctypes.pythonapi.PyCapsule_New
    new.restype, new.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

    class Producer:
        def __arrow_c_stream__(self, requested_schema=None):
            return new(ctypes.addressof(stream), b"arrow_array_stream", None)

    with pytest.raises(ValueError, match="1 child arrays for 2 child fields"):
        volas.DataFrame.from_arrow(Producer())
