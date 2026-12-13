"""Every NumPy void dtype (plain or structured) is rejected on export."""

import numpy as np
import pytest

from volas import DataFrame, errors


def _make_column(dtype_label, has_missing):
    mask = [False, True] if has_missing else [False, False]
    if dtype_label == "F64":
        arr = np.array([1.5, 2.5], dtype=np.float64)
        return np.ma.array(arr, mask=mask) if has_missing else arr, "float64"
    if dtype_label == "F32":
        arr = np.array([1.5, 2.5], dtype=np.float32)
        return np.ma.array(arr, mask=mask) if has_missing else arr, "float32"
    if dtype_label == "I64":
        arr = np.array([300, -1], dtype=np.int64)
        return np.ma.array(arr, mask=mask) if has_missing else arr, "int64"
    if dtype_label == "I32":
        arr = np.array([300, -1], dtype=np.int32)
        return np.ma.array(arr, mask=mask) if has_missing else arr, "int32"
    if dtype_label == "Bool":
        arr = np.array([True, False], dtype=np.bool_)
        return np.ma.array(arr, mask=mask) if has_missing else arr, "bool"
    if dtype_label == "Datetime":
        vals = ["2024-01-01T00:00:00", "NaT" if has_missing else "2024-01-02T00:00:00"]
        return np.array(vals, dtype="datetime64[ns]"), "datetime64[ns]"
    if dtype_label == "Utf8":
        return (["alpha", None] if has_missing else ["alpha", "beta"]), "str"
    raise AssertionError(f"unexpected dtype_label: {dtype_label}")


SOURCE_DTYPES = ("F64", "F32", "I64", "I32", "Bool", "Datetime", "Utf8")
VOID_TARGETS = (*(f"V{size}" for size in (0, 1, 4, 8, 16)), "i4,f8")
ENTRIES = (
    "Series.to_numpy",
    "Series.__array__",
    "np.asarray(series)",
    "DataFrame.to_numpy",
    "DataFrame.__array__",
    "np.asarray(df)",
    "fill_into",
)


def _invoke_export(df, entry, target):
    if entry == "Series.to_numpy":
        return df["x"].to_numpy(dtype=target)
    if entry == "Series.__array__":
        return df["x"].__array__(dtype=target)
    if entry == "np.asarray(series)":
        return np.asarray(df["x"], dtype=target)
    if entry == "DataFrame.to_numpy":
        return df.to_numpy(dtype=target)
    if entry == "DataFrame.__array__":
        return df.__array__(dtype=target)
    if entry == "np.asarray(df)":
        return np.asarray(df, dtype=target)
    if entry == "fill_into":
        out = np.empty((len(df), 1), dtype=target)
        return df.fill_into(out)
    raise AssertionError(f"unexpected entry: {entry}")


@pytest.mark.parametrize("source_dtype", SOURCE_DTYPES)
@pytest.mark.parametrize("has_missing", [False, True], ids=["dense", "missing"])
@pytest.mark.parametrize("target", VOID_TARGETS)
@pytest.mark.parametrize("entry", ENTRIES)
def test_void_export_rejected_table(source_dtype, has_missing, target, entry):
    # NumPy's PyArray_FromAny calls __array__(dtype=None) for unsized flexible
    # dtypes (V0/V/void) and casts the returned native ndarray itself, so volas
    # never receives the void dtype through np.asarray; __array__(dtype=target)
    # covers volas's own __array__ entry for unsized void.
    if entry.startswith("np.asarray(") and np.dtype(target).itemsize == 0:
        pytest.skip("NumPy calls __array__(dtype=None) for unsized void")
    values, expected_dtype = _make_column(source_dtype, has_missing)
    df = DataFrame({"x": values})
    assert df["x"].dtype == expected_dtype
    assert df["x"].na_count() == (1 if has_missing else 0)

    with pytest.raises(errors.UnsupportedDTypeError) as exc_info:
        _invoke_export(df, entry, target)

    message = str(exc_info.value)
    assert str(np.dtype(target)) in message
    assert ".to_numpy().view(" in message


@pytest.mark.parametrize(
    "target",
    ("V", "void", "f4,f4", "S4,S4", f"(2,)V{4}", "(2,)f4,f4", np.dtype((np.void, 4))),
)
@pytest.mark.parametrize("has_missing", [False, True], ids=["dense", "missing"])
def test_void_export_rejected_exec_row_and_variants(target, has_missing):
    values, _ = _make_column("I64", has_missing)
    df = DataFrame({"x": values})
    row = df.iloc[0]

    expected_dtype = np.dtype(target)
    out = np.empty((len(df), 1), dtype=target)
    calls = [
        (lambda: df["x"].to_numpy(dtype=target), expected_dtype),
        (lambda: df["x"].to_numpy(dtype=target, na_value=b""), expected_dtype),
        (lambda: df["x"].__array__(dtype=target), expected_dtype),
        (lambda: df.to_numpy(dtype=target), expected_dtype),
        (lambda: df.to_numpy(dtype=target, na_value=b""), expected_dtype),
        (lambda: df.__array__(dtype=target), expected_dtype),
        (lambda: df.exec("x", dtype=target), expected_dtype),
        (lambda: df.exec("x", dtype=target, na_value=b""), expected_dtype),
        (lambda: row.to_numpy(dtype=target), expected_dtype),
        (lambda: row.__array__(dtype=target), expected_dtype),
        (lambda: df.fill_into(out), out.dtype),
    ]
    if expected_dtype.itemsize != 0:
        calls.append((lambda: np.asarray(row, dtype=target), expected_dtype))
    for call, descr in calls:
        with pytest.raises(errors.UnsupportedDTypeError) as exc_info:
            call()
        message = str(exc_info.value)
        assert str(descr) in message
        assert ".to_numpy().view(" in message


def test_raw_bytes_available_via_to_numpy_view():
    df = DataFrame({"x": np.array([300, -1], dtype=np.int64)})
    raw = df["x"].to_numpy().view(np.dtype((np.void, 8)))
    assert raw.dtype == np.dtype((np.void, 8))
    assert raw.tobytes() == np.array([300, -1], dtype=np.int64).tobytes()
