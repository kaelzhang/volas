"""Flexible NumPy export targets resolve their width and units before any row-sized array."""

from __future__ import annotations

import json

import numpy as np
import pytest

from test.export_peak_measurement import required_interval_peak
from test.host_cap import run_capped
from volas import DataFrame

RSS_LIMIT_BYTES = 256 * 1024 * 1024
MARKER = "NUMPY_TARGET_WIDTH "
OPERATIONS = [
    "Series.to_numpy(dtype='U')",
    "DataFrame.to_numpy(dtype='S')",
    "DataFrame.to_numpy(dtype='U')",
    "df.exec('x', dtype='U')",
]

# One long ASCII cell sets the width of every row. The output is the row count
# times that width, measured independently with `len`, in NumPy's bytes per
# character (four for Unicode, one for bytes).
_BODY = """
import json

import volas
from test.export_peak_measurement import measure_interval

n = cap // 4096 + 128
values = ["x" * 4096] + ["ab"] * (n - 1)
frame = volas.DataFrame({"x": values})
series = frame["x"]
width = max(len(value) for value in values)
operations = (
    ("Series.to_numpy(dtype='U')", lambda: series.to_numpy(dtype="U"), 4),
    ("DataFrame.to_numpy(dtype='S')", lambda: frame.to_numpy(dtype="S"), 1),
    ("DataFrame.to_numpy(dtype='U')", lambda: frame.to_numpy(dtype="U"), 4),
    ("df.exec('x', dtype='U')", lambda: frame.exec("x", dtype="U"), 4),
)
for name, operation, char_bytes in operations:
    converted = None
    with measure_interval() as measurement:
        try:
            converted = operation()
        except MemoryError as error:
            refusal = str(error)
        else:
            refusal = None
    del converted
    print("NUMPY_TARGET_WIDTH " + json.dumps({
        "operation": name,
        "refusal": refusal,
        **measurement,
        "cap": cap,
        "output": char_bytes * width * n,
    }), flush=True)
"""


def test_flexible_targets_refuse_before_a_trial_conversion(host_cap_library):
    rc, stdout, stderr, peak_rss, killed = run_capped(_BODY, host_cap_library, measure_peak=True)
    assert not killed and rc == 0, (rc, stdout, stderr, peak_rss)
    assert peak_rss < RSS_LIMIT_BYTES, peak_rss
    results = [json.loads(line[len(MARKER):]) for line in stdout.splitlines() if line.startswith(MARKER)]
    assert [result["operation"] for result in results] == OPERATIONS, stdout
    for result in results:
        assert result["output"] > result["cap"], result
        assert result["refusal"] is not None and "physical memory" in result["refusal"], result
        peak = required_interval_peak(result)
        assert peak < result["cap"] // 2, result


def _reference(cells: list, dtype: str) -> np.ndarray:
    """NumPy's own conversion of the exported cell sequence."""
    return np.array(cells, dtype=object).astype(dtype)


def _assert_same(result: np.ndarray, reference: np.ndarray) -> None:
    assert result.dtype == reference.dtype
    assert result.dtype.str == reference.dtype.str
    assert result.dtype.itemsize == reference.dtype.itemsize
    assert result.shape == reference.shape
    assert result.tolist() == reference.tolist()


TEXT_CASES = [
    pytest.param(["a", "abcd", "é", "\U0001F600xy"], "U", {}, ["a", "abcd", "é", "\U0001F600xy"], id="mixed-width-unicode"),
    pytest.param(["a", "abcd", ""], "S", {}, ["a", "abcd", ""], id="mixed-width-bytes"),
    pytest.param(["ab", None, "abcdef"], "U", {}, ["ab", None, "abcdef"], id="masked-unicode"),
    pytest.param(["ab", None], "S", {}, ["ab", None], id="masked-bytes"),
    pytest.param(["ab", None], "U", {"na_value": "longer-fill"}, ["ab", "longer-fill"], id="fill-unicode"),
    pytest.param(["ab", None], "S", {"na_value": b"zzz"}, ["ab", b"zzz"], id="fill-bytes"),
    pytest.param(["ab", None], ">U", {}, ["ab", None], id="non-native-unsized"),
    pytest.param(["ab", None, "c"], ">U8", {}, ["ab", None, "c"], id="non-native-fixed"),
]


@pytest.mark.parametrize(("cells", "dtype", "kwargs", "expected"), TEXT_CASES)
def test_series_text_target_matches_numpy_sequence_conversion(cells, dtype, kwargs, expected):
    series = DataFrame({"x": cells})["x"]
    if None in cells and not kwargs:
        with pytest.raises(TypeError, match="without na_value"):
            series.to_numpy(dtype=dtype)
        fill = b"None" if dtype == "S" else "None"
        kwargs = {"na_value": fill}
        expected = [fill if cell is None else cell for cell in expected]
    _assert_same(series.to_numpy(dtype=dtype, **kwargs), _reference(expected, dtype))


@pytest.mark.parametrize(("cells", "dtype", "kwargs", "expected"), TEXT_CASES)
def test_frame_text_target_matches_numpy_sequence_conversion(cells, dtype, kwargs, expected):
    frame = DataFrame({"x": cells, "y": ["w"] * len(cells)})
    if None in cells and not kwargs:
        with pytest.raises(TypeError, match="without na_value"):
            frame.to_numpy(dtype=dtype)
        if dtype == ">U8":
            with pytest.raises(TypeError, match="without na_value"):
                np.asarray(frame, dtype=dtype)
        fill = b"None" if dtype == "S" else "None"
        kwargs = {"na_value": fill}
        expected = [fill if cell is None else cell for cell in expected]
    reference = _reference([[cell, "w"] for cell in expected], dtype)
    _assert_same(frame.to_numpy(dtype=dtype, **kwargs), reference)
    if not kwargs:
        _assert_same(np.asarray(frame, dtype=dtype), reference)
    elif dtype == ">U8":
        _assert_same(np.asarray(frame.fillna("None"), dtype=dtype), reference)


@pytest.mark.parametrize("dtype", ["U", "S"])
def test_empty_text_target_matches_numpy_sequence_conversion(dtype):
    series = DataFrame({"x": ["a"]}).head(0)["x"]
    _assert_same(series.to_numpy(dtype=dtype), _reference([], dtype))


@pytest.mark.parametrize("dtype", ["U", "S"])
def test_all_missing_text_target_matches_numpy_sequence_conversion(dtype):
    series = DataFrame({"x": ["a", None, None]})["x"].iloc[1:]
    with pytest.raises(TypeError, match="without na_value"):
        series.to_numpy(dtype=dtype)
    fill = b"None" if dtype == "S" else "None"
    _assert_same(series.to_numpy(dtype=dtype, na_value=fill), _reference([None, None], dtype))


def test_typed_source_keeps_numpy_dtype_sized_width():
    values = np.array([1.5, 2.25])
    _assert_same(DataFrame({"a": values}).to_numpy(dtype="U"), values.astype("U").reshape(2, 1))
    _assert_same(DataFrame({"a": values})["a"].to_numpy(dtype="S"), values.astype("S"))


def test_generic_datetime_target_resolves_the_finest_spelled_unit():
    cells = ["2024-01-01", "2024-01-01T05", None]
    with pytest.raises(TypeError, match="cannot convert a string column"):
        DataFrame({"x": cells})["x"].to_numpy(dtype="M8")


def test_generic_datetime_target_keeps_native_instant_units():
    stamps = np.array(["2024-01-01T00:00:00.000000001", "NaT"], dtype="datetime64[ns]")
    result = DataFrame({"t": stamps}).to_numpy(dtype="M8")
    assert np.datetime_data(result.dtype) == ("ns", 1)
    assert result[:, 0].view("i8").tolist() == stamps.view("i8").tolist()


def test_fixed_width_non_native_byte_order_is_kept():
    result = DataFrame({"a": [1, 2]}).to_numpy(dtype=">i4")
    assert result.dtype.str == ">i4"
    assert result.ravel().tolist() == [1, 2]


def test_frame_row_series_and_exec_use_the_same_inferred_text_target():
    from volas import NA

    frame = DataFrame({"x": [2, NA]})
    row = frame.iloc[1]
    dtype = np.array([2], dtype=np.int64).astype("U").dtype
    outputs = (frame.to_numpy(dtype="U", na_value="missing"),
               frame["x"].to_numpy(dtype="U", na_value="missing"),
               frame.exec("x", dtype="U", na_value="missing"))
    for result in outputs:
        assert result.dtype == dtype
        assert result.ravel().tolist() == ["2", "missing"]
    result = row.to_numpy(dtype="U", na_value="missing")
    assert result.dtype == dtype
    assert result.ravel().tolist() == ["missing"]
