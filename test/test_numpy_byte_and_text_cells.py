"""NumPy byte-string, void and text values written into cells or inferred in lists.

A NumPy value's kind comes from its stored dtype. Byte-string (`S`) and void (`V`)
values hold raw bytes, and bytes have no volas dtype, so every cell-write and
list-inference entry refuses them the way a 1-D byte-string or void array is
refused. Text (`U`, `StringDType`) is a text cell and is never parsed as a number.
A refusal decided by the kind happens before the value is unboxed, so its memory
peak does not grow with the payload. Complex and timedelta values have no volas dtype
either: like bytes, a masked one is refused by its kind before its mask is read.
"""

import gc
import re
import tracemalloc

import numpy as np
import pytest

import volas

from .common import BYTES_REFUSAL, COMPLEX_REFUSAL, TIMEDELTA_REFUSAL

# b"1.5" is valid float text: before the kind was read, `float()` parsed these
# bytes and wrote 1.5 into the numeric column.
_VOID = np.void(b"1.5")
_BINARY_VALUES = {
    "void-scalar": lambda: _VOID,
    "void-0d": lambda: np.array(_VOID),
    # All-zero bytes are no float text: the old path raised ValueError from float().
    "void-0d-zeros": lambda: np.zeros((), dtype=np.dtype((np.void, 4))),
    "void-in-object-0d": lambda: np.array(_VOID, dtype=object),
    "masked-void-0d": lambda: np.ma.array(np.array(_VOID), mask=True),
    "bytes-0d": lambda: np.array(b"1.5"),
    "masked-bytes-0d": lambda: np.ma.array(np.array(b"1.5"), mask=True),
    "bytes-scalar": lambda: np.bytes_(b"1.5"),
}


def _series():
    return volas.DataFrame({"x": [1.0, None, 3.0]})["x"]


def _frame():
    return volas.DataFrame({"a": [1.0, None, 3.0], "i": [1, 2, 3]})


def _set_series(key):
    def write(value):
        s = _series()
        s[key] = value
    return write


def _set_series_indexer(indexer):
    def write(value):
        s = _series()
        getattr(s, indexer)[0] = value
    return write


def _set_frame_indexer(indexer, key):
    def write(value):
        df = _frame()
        getattr(df, indexer)[key] = value
    return write


def _set_frame_rows(mask):
    def write(value):
        df = _frame()
        df[mask] = value
    return write


def _set_frame_column(value):
    df = _frame()
    df["b"] = value


def _append(value):
    _frame().append({"a": value, "i": 4})


_FALSE_TRUE_FALSE = [False, True, False]

# Every entry that reads one value as a cell of a float64 column.
_NUMERIC_CELL_ENTRIES = {
    "list": lambda v: volas.DataFrame({"a": [v, v]}),
    "list-mixed": lambda v: volas.DataFrame({"a": [1.0, v]}),
    "setitem": _set_series(0),
    "series-iloc": _set_series_indexer("iloc"),
    "series-loc": _set_series_indexer("loc"),
    "frame-iloc": _set_frame_indexer("iloc", (0, 0)),
    "frame-loc": _set_frame_indexer("loc", (0, "a")),
    "frame-iat": _set_frame_indexer("iat", (0, 0)),
    "frame-at": _set_frame_indexer("at", (0, "a")),
    "frame-rows": _set_frame_rows([True, False, False]),
    "frame-no-rows": _set_frame_rows([False, False, False]),
    "frame-cells": lambda v: _set_frame_rows(volas.DataFrame({"a": _FALSE_TRUE_FALSE, "i": _FALSE_TRUE_FALSE}))(v),
    "column": _set_frame_column,
    "series-fillna": lambda v: _series().fillna(v),
    "frame-fillna": lambda v: _frame().fillna(v),
    "series-where": lambda v: _series().where(volas.DataFrame({"m": _FALSE_TRUE_FALSE})["m"], v),
    "frame-where": lambda v: _frame().where(volas.DataFrame({"a": _FALSE_TRUE_FALSE, "i": [True] * 3}), v),
    "series-replace": lambda v: _series().replace(1.0, v),
    "series-replace-operand": lambda v: _series().replace(v, 2.0),
    "frame-replace": lambda v: _frame().replace(1.0, v),
    "isin": lambda v: _series().isin([v]),
    "append": _append,
    "add": lambda v: _series() + v,
    "multiply": lambda v: _series() * v,
    "less": lambda v: _series() < v,
    "equal": lambda v: _series() == v,
    "frame-equal": lambda v: _frame() == v,
}


@pytest.mark.parametrize("entry", list(_NUMERIC_CELL_ENTRIES))
@pytest.mark.parametrize("value", list(_BINARY_VALUES))
def test_numpy_bytes_and_void_are_refused_on_every_cell_entry(entry, value):
    with pytest.raises(TypeError, match=BYTES_REFUSAL):
        _NUMERIC_CELL_ENTRIES[entry](_BINARY_VALUES[value]())


@pytest.mark.parametrize("value", list(_BINARY_VALUES))
def test_numpy_bytes_and_void_are_refused_by_a_text_column(value):
    s = volas.DataFrame({"s": ["a", "b"]})["s"]
    with pytest.raises(TypeError, match=BYTES_REFUSAL):
        s[0] = _BINARY_VALUES[value]()
    with pytest.raises(TypeError, match=BYTES_REFUSAL):
        s.fillna(_BINARY_VALUES[value]())


# A masked 0-d value of a kind no volas dtype holds: its hidden value (1j, one second)
# was once never looked at, and the cell entries wrote a missing cell for it while a
# whole-column write and a 1-D masked array of the same kind refused it.
_NO_DTYPE_MASKED_VALUES = {
    "masked-complex-0d": (lambda: np.ma.array(np.array(1j), mask=True), COMPLEX_REFUSAL),
    "masked-timedelta-0d": (lambda: np.ma.array(np.array(np.timedelta64(1, "s")), mask=True), TIMEDELTA_REFUSAL),
}


@pytest.mark.parametrize("entry", list(_NUMERIC_CELL_ENTRIES))
@pytest.mark.parametrize("value", list(_NO_DTYPE_MASKED_VALUES))
def test_masked_complex_and_timedelta_are_refused_on_every_cell_entry(entry, value):
    make, refusal = _NO_DTYPE_MASKED_VALUES[value]
    with pytest.raises(TypeError, match=refusal):
        _NUMERIC_CELL_ENTRIES[entry](make())


@pytest.mark.parametrize("value", list(_NO_DTYPE_MASKED_VALUES))
def test_masked_complex_and_timedelta_are_refused_by_text_and_datetime_columns(value):
    make, refusal = _NO_DTYPE_MASKED_VALUES[value]
    s = volas.DataFrame({"s": ["a", None]})["s"]
    t = volas.DataFrame({"t": volas.to_datetime(["2024-01-02", None])})["t"]
    for column in (s, t):
        with pytest.raises(TypeError, match=refusal):
            column[0] = make()
        with pytest.raises(TypeError, match=refusal):
            column.fillna(make())


# The 1-D masked path refuses the same kinds with the same refusal, the mask unread.
@pytest.mark.parametrize(
    ("values", "refusal"),
    [
        (np.ma.array(np.array([1j]), mask=[True]), COMPLEX_REFUSAL),
        (np.ma.array(np.array([np.timedelta64(1, "s")]), mask=[True]), TIMEDELTA_REFUSAL),
    ],
    ids=["complex", "timedelta"],
)
def test_masked_complex_and_timedelta_arrays_are_refused_as_columns(values, refusal):
    with pytest.raises(TypeError) as raised:
        volas.DataFrame({"a": values})
    assert re.fullmatch(refusal, str(raised.value))
    df = _frame()
    with pytest.raises(TypeError, match=refusal):
        df["b"] = np.ma.array(np.ma.getdata(values).repeat(3), mask=[True] * 3)


def test_numpy_bytes_refusal_names_no_payload():
    with pytest.raises(TypeError) as raised:
        _series().fillna(np.array(b"payload-text"))
    assert "payload" not in str(raised.value)


_TEXT_VALUES = {
    "U": lambda text: np.array(text),
    "StringDType": lambda text: np.array(text, dtype=np.dtypes.StringDType()),
    "StringDType-na": lambda text: np.array(text, dtype=np.dtypes.StringDType(na_object=None)),
}

# Each text entry refuses "1.5" with its own TypeError: text is never read as a number.
_NUMERIC_TEXT_REFUSALS = {
    "setitem": (_set_series(0), "expected a number"),
    "frame-loc": (_set_frame_indexer("loc", (0, "a")), "expected a number"),
    "bool-column": (lambda v: volas.DataFrame({"b": [True]})["b"].__setitem__(0, v), "expected a bool"),
    "series-fillna": (lambda v: _series().fillna(v), "fill must be a number"),
    "frame-fillna": (lambda v: _frame().fillna(v), "fill must be a number"),
    "series-replace": (lambda v: _series().replace(1.0, v), "expected a number"),
    "add": (lambda v: _series() + v, "unsupported operand for a Series operation"),
    "less": (lambda v: _series() < v, "unsupported operand for a comparison"),
    "logical-and": (lambda v: volas.DataFrame({"b": [True]})["b"] & v, "bitwise operands require boolean or integer dtype"),
    "append": (_append, "expected a number"),
}


@pytest.mark.parametrize("entry", list(_NUMERIC_TEXT_REFUSALS))
@pytest.mark.parametrize("kind", list(_TEXT_VALUES))
def test_numpy_text_is_never_parsed_as_a_number(entry, kind):
    write, message = _NUMERIC_TEXT_REFUSALS[entry]
    with pytest.raises(TypeError, match=message):
        write(_TEXT_VALUES[kind]("1.5"))


@pytest.mark.parametrize("kind", list(_TEXT_VALUES))
def test_numpy_text_fills_and_matches_text_cells(kind):
    text = _TEXT_VALUES[kind]
    s = volas.DataFrame({"s": ["a", None, "c"]})["s"]
    assert s.fillna(text("z")).to_list() == ["a", "z", "c"]
    assert s.where(volas.DataFrame({"m": [True, False, True]})["m"], text("y")).to_list() == ["a", "y", "c"]
    assert s.replace(text("a"), text("b")).to_list() == ["b", volas.NA, "c"]
    assert (s == text("c")).to_list() == [False, volas.NA, True]
    s[1] = text("q")
    assert s.to_list() == ["a", "q", "c"]
    df = volas.DataFrame({"s": ["a", "c"]})
    assert df.replace(text("c"), text("d"))["s"].to_list() == ["a", "d"]
    df["t"] = text("w")
    assert df["t"].to_list() == ["w", "w"]
    assert volas.DataFrame({"s": [text("a"), "b"]})["s"].to_list() == ["a", "b"]


@pytest.mark.parametrize("kind", list(_TEXT_VALUES))
def test_numpy_text_reads_as_a_datetime_cell(kind):
    df = volas.DataFrame({"t": volas.to_datetime(["2024-01-02", "2024-01-03"])})
    df.loc[0, "t"] = _TEXT_VALUES[kind]("2024-05-06")
    assert str(df["t"].to_list()[0]).startswith("2024-05-06")


def test_numpy_text_missing_sentinel_is_a_missing_cell():
    missing = np.array(None, dtype=np.dtypes.StringDType(na_object=None))
    filled = _series().fillna(missing)
    assert filled.to_list()[1] is volas.NA
    s = volas.DataFrame({"s": ["a", "b"]})["s"]
    s[0] = missing
    assert s.to_list() == [volas.NA, "b"]


def test_masked_numpy_text_is_a_missing_cell():
    s = volas.DataFrame({"s": ["a", "b"]})["s"]
    s[0] = np.ma.array(np.array("z"), mask=True)
    assert s.to_list() == [volas.NA, "b"]


def _payload(kind, size):
    if kind == "V":
        return np.zeros((), dtype=f"V{size}")
    if kind == "StringDType":
        return np.array("1" * size, dtype=np.dtypes.StringDType())
    if kind == "U":
        return np.array("1" * size, dtype=f"U{size}")
    return np.array(b"1" * size, dtype=f"S{size}")


# Entries whose refusal is decided by the kind alone, for text as well as bytes.
_TEXT_CELLS = {"list", "list-mixed", "isin", "column", "series-replace-operand", "frame-no-rows"}
# A list, a whole column, a replace operand that matches nothing and a write to no
# rows all take text as it is, so only bytes are refused there.
_KIND_CASES = [
    (entry, kind)
    for entry in _NUMERIC_CELL_ENTRIES
    for kind in ("S", "V", "U", "StringDType")
    if kind in {"S", "V"} or entry not in _TEXT_CELLS
]


@pytest.mark.parametrize("size", [64 * 1024, 256 * 1024], ids=["64KiB", "256KiB"])
@pytest.mark.parametrize(("entry", "kind"), _KIND_CASES)
def test_kind_refusal_peak_does_not_grow_with_the_payload(entry, kind, size):
    value = _payload(kind, size)
    gc.collect()
    tracemalloc.start()
    try:
        with pytest.raises(TypeError):
            _NUMERIC_CELL_ENTRIES[entry](value)
    finally:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    # Both sizes share one fixed allowance for frame setup, dispatch and the exception.
    assert peak < 16 * 1024, f"{entry} refused {kind}{size} with a {peak}-byte peak"
