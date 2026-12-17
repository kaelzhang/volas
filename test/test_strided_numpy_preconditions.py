"""Regression tests for unified checked strided NumPy input preconditions."""

import subprocess
import sys

import numpy as np
import pytest

import volas
import volas_rs

NUMPY_STRIDE_MSG = "NumPy array stride exceeds the addressable range"
MASKED_STRIDE_MSG = "NumPy masked array stride exceeds the addressable range"


def _overflowing_i64_array() -> np.ndarray:
    base = np.array([1], dtype=np.int64)
    return np.lib.stride_tricks.as_strided(base, shape=(3,), strides=((1 << 62),))


def _overflowing_bool_array() -> np.ndarray:
    base = np.array([False], dtype=np.bool_)
    return np.lib.stride_tricks.as_strided(base, shape=(3,), strides=((1 << 62),))


def _assert_unpickle_raises_in_subprocess(build_state_code: str, expected_msg: str) -> None:
    """Run ``volas_rs._unpickle(state)`` in a child process so a native crash fails cleanly."""
    script = f"""
import numpy as np
import volas
import volas_rs

def _overflowing_i64_array():
    base = np.array([1], dtype=np.int64)
    return np.lib.stride_tricks.as_strided(base, shape=(3,), strides=((1 << 62),))

{build_state_code}

try:
    volas_rs._unpickle(state)
except Exception as exc:
    if type(exc) is ValueError and str(exc) == {expected_msg!r}:
        print("OK")
        raise SystemExit(0)
    print(f"WRONG_EXC: {{type(exc).__name__}}: {{exc}}")
    raise SystemExit(2)
print("NO_EXC")
raise SystemExit(3)
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and proc.stdout.strip() == "OK", (
        f"expected ValueError({expected_msg!r}), got returncode={proc.returncode}, "
        f"stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    )


def test_unpickle_rejects_stride_overflow_in_int64_index() -> None:
    _assert_unpickle_raises_in_subprocess(
        'state = volas.DataFrame({"a": [1, 2, 3]}, index=[10, 20, 30]).__reduce__()[1][0]\n'
        'state["index"]["labels"] = _overflowing_i64_array()',
        NUMPY_STRIDE_MSG,
    )


def test_unpickle_rejects_stride_overflow_in_datetime_index() -> None:
    _assert_unpickle_raises_in_subprocess(
        'idx = np.array([10, 20, 30], dtype="datetime64[ns]")\n'
        'state = volas.DataFrame({"a": [1, 2, 3]}, index=idx).__reduce__()[1][0]\n'
        'state["index"]["labels"] = _overflowing_i64_array()',
        NUMPY_STRIDE_MSG,
    )


def test_unpickle_rejects_stride_overflow_in_column_payload() -> None:
    # Single-column payload rejection.
    state = volas.DataFrame({"a": [1, 2, 3]}).__reduce__()[1][0]
    name, (kind, _values, valid) = state["columns"][0]
    state["columns"][0] = (name, (kind, _overflowing_i64_array(), valid))
    with pytest.raises(ValueError, match=f"^{NUMPY_STRIDE_MSG}$"):
        volas_rs._unpickle(state)

    # Phase-1 admission must reject column 0's overflowing stride before inspecting column 1.
    two_col = volas.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}).__reduce__()[1][0]
    name0, (kind0, _values0, valid0) = two_col["columns"][0]
    two_col["columns"][0] = (name0, (kind0, _overflowing_i64_array(), valid0))
    two_col["columns"][1] = ("b", ("bogus_dtype", np.array([4, 5, 6], dtype=np.int64), None))
    with pytest.raises(ValueError, match=f"^{NUMPY_STRIDE_MSG}$"):
        volas_rs._unpickle(two_col)


def test_unpickle_rejects_stride_overflow_in_datetime_column() -> None:
    _assert_unpickle_raises_in_subprocess(
        'ts = np.array([10, 20, 30], dtype="datetime64[ns]")\n'
        'state = volas.DataFrame({"ts": ts, "b": [1, 2, 3]}).__reduce__()[1][0]\n'
        'name, (kind, _values, valid) = state["columns"][0]\n'
        'state["columns"][0] = (name, (kind, _overflowing_i64_array(), valid))\n'
        'state["columns"][1] = ("b", ("bogus_dtype", np.array([1, 2, 3], dtype=np.int64), None))',
        NUMPY_STRIDE_MSG,
    )


def test_masked_array_rejects_stride_overflow_in_data_or_mask() -> None:
    bad_data = np.ma.MaskedArray(
        _overflowing_i64_array(),
        mask=np.array([False, False, False], dtype=np.bool_),
        copy=False,
    )
    with pytest.raises(ValueError, match=f"^{MASKED_STRIDE_MSG}$"):
        volas.DataFrame({"a": bad_data})

    df = volas.DataFrame({"seed": [1, 2, 3]})
    with pytest.raises(ValueError, match=f"^{MASKED_STRIDE_MSG}$"):
        df["b"] = bad_data

    bad_mask = np.ma.MaskedArray(
        np.array([1, 2, 3], dtype=np.int64),
        mask=_overflowing_bool_array(),
        copy=False,
    )
    with pytest.raises(ValueError, match=f"^{MASKED_STRIDE_MSG}$"):
        volas.DataFrame({"a": bad_mask})

    with pytest.raises(ValueError, match=f"^{MASKED_STRIDE_MSG}$"):
        df["b"] = bad_mask


def test_ndarray_rejects_stride_overflow_in_dataframe_and_setitem() -> None:
    bad_i64 = _overflowing_i64_array()
    bad_bool = _overflowing_bool_array()
    df = volas.DataFrame({"seed": [1, 2, 3]})

    for bad in (bad_i64, bad_bool):
        with pytest.raises(ValueError, match=f"^{NUMPY_STRIDE_MSG}$"):
            volas.DataFrame({"a": bad})
        with pytest.raises(ValueError, match=f"^{NUMPY_STRIDE_MSG}$"):
            df["b"] = bad


@pytest.mark.parametrize(
    ("dtype_str", "values"),
    [
        (">f8", [1.5, 2.5, 3.5]),
        (">f4", [1.5, 2.5, 3.5]),
        (">f2", [1.5, 2.5, 3.5]),
        (">i8", [10, 20, 30]),
        (">i4", [10, 20, 30]),
        (">i2", [10, 20, 30]),
        ("i1", [10, 20, 30]),
        (">u8", [10, 20, 30]),
        (">u4", [10, 20, 30]),
        (">u2", [10, 20, 30]),
        ("u1", [10, 20, 30]),
        ("?", [True, False, True]),
    ],
)
def test_masked_array_swapped_and_reversed_stride_roundtrip(
    dtype_str: str, values: list[object]
) -> None:
    raw = np.array(values, dtype=np.dtype(dtype_str))[::-1]
    mask = np.array([False, True, False], dtype=np.bool_)[::-1]
    ma = np.ma.MaskedArray(raw, mask=mask, copy=False)
    expected = [values[2], volas.NA, values[0]]

    df = volas.DataFrame({"a": ma})
    assert df["a"].to_list() == expected

    df2 = volas.DataFrame({"seed": [0, 1, 2]})
    df2["a"] = ma
    assert df2["a"].to_list() == expected


def test_strided_and_reversed_ndarray_and_unpickle_roundtrip() -> None:
    arr = np.array([10, 20, 30, 40, 50, 60], dtype=">i8")[::-2]
    bools = np.array([True, False, False, True, True, False], dtype=np.bool_)[::-2]

    df = volas.DataFrame({"x": arr})
    df["flag"] = bools
    assert df["x"].to_list() == [60, 40, 20]
    assert df["flag"].to_list() == [False, True, False]

    state = volas.DataFrame({"a": [60, 40, 20]}, index=[100, 200, 300]).__reduce__()[1][0]
    state["index"]["labels"] = np.array([300, 200, 100], dtype=">i8")[::-1]
    name, (kind, _values, valid) = state["columns"][0]
    state["columns"][0] = (name, (kind, arr, valid))
    restored = volas_rs._unpickle(state)
    assert restored.index.tolist() == [100, 200, 300]
    assert restored["a"].to_list() == [60, 40, 20]
