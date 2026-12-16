"""Appending stays in place while an earlier Series or export of the frame is alive.

A Series, a DLPack array or an Arrow array taken from a frame is a snapshot of the
rows the frame held at that moment. The frame keeps appending into the same
storage past those rows — no whole-column copy per bar — and the snapshot never
sees a later append or a later rewrite of the forming row. Only a write into rows a
live snapshot holds copies the column first.

Storage identity is checked by address, never by a timer.
"""

import numpy as np
import pytest

from volas import NA, DataFrame, Series

OHLCV = ("open", "high", "low", "close", "volume")
T0 = np.datetime64("2026-01-01T00:00", "ns")
MINUTE = np.timedelta64(1, "m")
N = 512


def _bar(i):
    c = 100.0 + 0.25 * i + 3.0 * np.sin(1.1 * i)
    return {"open": c - 0.3, "high": c + 1.5, "low": c - 1.5, "close": c, "volume": 1000.0 + i}


def _rows(lo, hi, index):
    data = {k: np.array([_bar(i)[k] for i in range(lo, hi)]) for k in OHLCV}
    if index == "range":
        return DataFrame(data)
    return DataFrame(data, index=T0 + np.arange(lo, hi) * MINUTE)


def _frame(index, name="close"):
    df = _rows(0, N, index)
    df[name]                                 # a cached directive column exists before the growth
    df.append(_rows(N, N + 1, index))        # the one growth: leaves spare for the next bars
    df[name]
    return df


def _address(series):
    array = series.to_arrow()
    return array.buffers()[1].address + array.offset * 8


def _hold(df, name, how):
    series = df[name]
    if how == "series":
        return series, 0
    if how == "dlpack":
        offset = series.na_count()
        if offset:
            with pytest.raises(BufferError, match="missing values"):
                np.from_dlpack(series)
            assert series.isna().to_list() == [True] * offset + [False] * (len(series) - offset)
            series = Series.from_arrow(series.to_arrow().slice(offset), copy=False)
        held = np.from_dlpack(series)
        assert held.__array_interface__["data"][0] == _address(df[name]) + offset * held.itemsize
        return held, offset
    return series.to_arrow(), 0


def _values(held):
    if isinstance(held, np.ndarray):
        return held.copy()
    if hasattr(held, "to_pylist"):                                 # a pyarrow array: nulls become NaN
        return np.array(held.to_pylist(), dtype=float)
    return np.asarray(held.to_numpy()).copy()


@pytest.mark.parametrize("index", ["range", "datetime"])
@pytest.mark.parametrize("how", ["series", "dlpack", "arrow"])
@pytest.mark.parametrize("name", ["close", "ma:5", "rsi:14", "close > open"])
def test_append_keeps_the_column_storage_while_a_view_is_held(index, how, name):
    if name == "close > open" and how != "series":
        pytest.skip("a bool column exports by copy")
    df = _frame(index, name)
    probe = "close" if name == "close > open" else name
    before = _address(df[probe])
    held, offset = _hold(df, name, how)
    snapshot = _values(held)
    for i in range(N + 1, N + 9):
        df.append(_rows(i, i + 1, index))
        assert _address(df[probe]) == before, f"bar {i}: the held {how} forced a column copy"
    assert len(df) == N + 9
    assert len(held) == N + 1 - offset
    np.testing.assert_array_equal(_values(held), snapshot)
    fresh = _rows(0, N + 9, index)
    np.testing.assert_array_equal(df[name].to_numpy(), fresh[name].to_numpy())


@pytest.mark.parametrize("how", ["series", "dlpack", "arrow"])
@pytest.mark.parametrize("name", ["close", "ma:5", "rsi:14"])
def test_a_forming_row_rewrite_is_invisible_to_a_held_view(how, name):
    df = _frame("datetime", name)
    held, offset = _hold(df, name, how)
    snapshot = _values(held)
    replacement = _rows(N + 40, N + 41, "range")
    df.append(DataFrame({k: replacement[k].to_numpy() for k in OHLCV}, index=[T0 + N * MINUTE]))
    assert len(df) == N + 1
    np.testing.assert_array_equal(_values(held), snapshot)
    assert df[name].to_numpy()[-1] != snapshot[-1]
    np.testing.assert_array_equal(df[name].to_numpy()[offset:-5], snapshot[:-5])


def _revise(df, row, salt):
    revised = _rows(N + 50 + salt, N + 51 + salt, "range")
    df.append(DataFrame({k: revised[k].to_numpy() for k in OHLCV}, index=[T0 + row * MINUTE]))


@pytest.mark.parametrize("name", ["close", "ma:5", "rsi:14"])
def test_a_forming_row_appended_after_the_view_is_rewritten_in_place(name):
    """A view of the closed bars does not make the forming bar's updates copy."""
    df = _frame("datetime", name)
    before = _address(df[name])
    held = df[name]
    snapshot = held.to_numpy().copy()
    df.append(_rows(N + 1, N + 2, "datetime"))                    # the forming bar opens
    for tick in range(5):                                          # and is revised in place
        _revise(df, N + 1, tick)
    assert _address(df[name]) == before, "a forming-row update copied the column"
    assert len(df) == N + 2
    np.testing.assert_array_equal(held.to_numpy(), snapshot)


@pytest.mark.parametrize("name", ["close", "ma:5", "rsi:14"])
def test_reading_between_forming_updates_costs_at_most_one_copy(name):
    """A transient read publishes the forming row while an older view is alive: the
    column moves off the shared storage at most once, then updates stay in place."""
    df = _frame("datetime", name)
    held = df[name]
    snapshot = held.to_numpy().copy()
    df.append(_rows(N + 1, N + 2, "datetime"))
    addresses = []
    for tick in range(8):
        addresses.append(_address(df[name]))                       # read, then drop
        _revise(df, N + 1, tick)
    assert len(set(addresses)) <= 2
    assert len(set(addresses[1:])) == 1, "the forming row kept copying after the column moved"
    np.testing.assert_array_equal(held.to_numpy(), snapshot)


def test_a_cell_write_copies_only_for_rows_a_held_view_can_read():
    j = OHLCV.index("close")
    later, held_row = _frame("range"), _frame("range")
    for df, row in ((later, N + 1), (held_row, 3)):
        before = _address(df["close"])
        held = df["close"]
        snapshot = held.to_numpy().copy()
        df.append(_rows(N + 1, N + 2, "range"))
        df.iat[row, j] = 7.0
        assert (_address(df["close"]) == before) == (df is later)
        np.testing.assert_array_equal(held.to_numpy(), snapshot)
        assert df["close"].iloc[row] == 7.0


def test_a_held_string_or_integer_column_is_a_snapshot_too():
    df = DataFrame({"sym": ["a", "b"], "qty": np.array([1, 2], dtype="int64"), "px": [1.0, 2.0]})
    df.append({"sym": "c", "qty": 3, "px": 3.0})
    held = {name: df[name] for name in ("sym", "qty", "px")}
    for i in range(4, 12):
        df.append({"sym": f"s{i}", "qty": i, "px": float(i)})
    assert held["sym"].to_list() == ["a", "b", "c"]
    assert held["qty"].to_list() == [1, 2, 3]
    assert held["px"].to_list() == [1.0, 2.0, 3.0]
    assert df["sym"].to_list()[-1] == "s11" and len(df) == 11


def _qty(i):
    """The test rows' nullable quantity: missing every seventh row."""
    return None if i % 7 == 0 else i


def _qty_frame(lo, hi, index):
    qty = [_qty(i) for i in range(lo, hi)]
    cells = {"px": np.arange(lo, hi, dtype=float), "qty": [NA if q is None else q for q in qty]}
    if index == "range":
        return DataFrame(cells)
    return DataFrame(cells, index=T0 + np.arange(lo, hi) * MINUTE)


def _qty_list(lo, hi):
    return [NA if _qty(i) is None else _qty(i) for i in range(lo, hi)]


@pytest.mark.parametrize("index", ["range", "datetime"])
def test_held_snapshots_of_a_nullable_column_never_see_later_bars(index):
    """A missing-value mask is a view like its values: every bar's Series stays the
    snapshot of its moment while appends cross several 64-row mask words."""
    df = _qty_frame(0, N, index)
    held = []
    for i in range(N, N + 150):
        held.append((i, df["qty"]))
        df.append(_qty_frame(i, i + 1, index))
    for rows, series in held:
        assert series.to_list() == _qty_list(0, rows), f"the snapshot of {rows} rows changed"
    assert df["qty"].to_list() == _qty_list(0, N + 150)
    assert df["qty"].to_list() == _qty_frame(0, N + 150, index)["qty"].to_list()


@pytest.mark.parametrize("rows", [N + 7, N + 8])
def test_a_forming_rewrite_of_a_masked_cell_is_invisible_to_a_held_view(rows):
    """The forming row's presence flips in place; the held view keeps its own."""
    df = _qty_frame(0, rows, "datetime")
    held = df["qty"]
    snapshot = held.to_list()
    for tick in range(4):
        qty = NA if tick % 2 == 0 else 5 + tick
        df.append(DataFrame({"px": [0.5], "qty": [qty]}, index=[T0 + (rows - 1) * MINUTE]))
        last = df["qty"].to_list()[-1]
        assert last is NA if tick % 2 == 0 else last == qty
    assert held.to_list() == snapshot
    assert df["qty"].to_list()[:-1] == snapshot[:-1]


def test_held_series_keep_their_string_index_while_labelled_bars_append():
    """String labels are views too: each Series keeps the labels of its moment, the
    frame appends new labels and revises the forming one in place of a copy."""
    label = lambda i: f"s{i:05d}"
    df = DataFrame({"px": np.arange(N, dtype=float)}, index=[label(i) for i in range(N)])
    held = []
    for i in range(N, N + 40):
        held.append((i, df["px"]))
        df.append(DataFrame({"px": [float(i)]}, index=[label(i)]))
        df.append(DataFrame({"px": [float(i) + 0.5]}, index=[label(i)]))     # the forming bar, revised
    for rows, series in held:
        assert list(series.index) == [label(i) for i in range(rows)]
        assert series.to_list()[-1] == (rows - 1 if rows == N else rows - 1 + 0.5)
    assert list(df.index) == [label(i) for i in range(N + 40)]
    assert df["px"].to_list() == [float(i) for i in range(N)] + [i + 0.5 for i in range(N, N + 40)]
    assert df.loc[label(N + 20), "px"] == N + 20.5
