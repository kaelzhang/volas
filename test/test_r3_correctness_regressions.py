"""Round-3 correctness regression tests (CD-C1, CD-I1, CD-I2).

Covers three boundary/borrow bugs in the Python adapter:
- CD-C1: `DataFrame.drop_duplicates(keep='none')` on 0-column frames hits
  `unreachable!()` instead of keeping unique rows (1-row) or empty (0 / >1 rows).
- CD-I1: `DataFrame.iat[i, j] = value` extracts `(Position, ColumnPosition)` before
  borrowing the parent frame, allowing `__index__` callbacks to mutate `df` reentrantly.
- CD-I2: `DataFrame.__getitem__` takes an exclusive mutable borrow before probing
  boolean-mask / column-list keys, rejecting read-only callbacks with `RuntimeError`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from volas import DataFrame


# --- CD-C1: zero-column DataFrame.drop_duplicates(keep="none") -----------------


@pytest.mark.parametrize(
    ("make_df", "expected_index"),
    [
        pytest.param(lambda: DataFrame({}), [], id="0-rows"),
        pytest.param(lambda: DataFrame({}, index=[10]), [10], id="1-row"),
        pytest.param(lambda: DataFrame({}, index=[10, 20, 30]), [], id="3-rows"),
        pytest.param(
            lambda: DataFrame({"a": [1.0, 2.0, 3.0]}, index=[10, 20, 30])[[]],
            [],
            id="3-rows-projected-empty",
        ),
    ],
)
def test_zero_column_drop_duplicates_keep_none_matches_duplicated(make_df, expected_index):
    df = make_df()
    assert df.shape[1] == 0

    out = df.drop_duplicates(keep="none")
    assert out.shape == (len(expected_index), 0)
    assert out.columns == []
    assert out.index.tolist() == expected_index

    dup = df.duplicated(keep="none").to_list()
    expected_from_duplicated = [
        label for label, is_dup in zip(df.index.tolist(), dup) if not is_dup
    ]
    assert out.index.tolist() == expected_from_duplicated


@pytest.mark.parametrize(
    ("make_df", "keep", "expected_index"),
    [
        pytest.param(lambda: DataFrame({}), "first", [], id="0-rows-first"),
        pytest.param(lambda: DataFrame({}), "last", [], id="0-rows-last"),
        pytest.param(lambda: DataFrame({}), "none", [], id="0-rows-none"),
        pytest.param(lambda: DataFrame({}, index=[10]), "first", [10], id="1-row-first"),
        pytest.param(lambda: DataFrame({}, index=[10]), "last", [10], id="1-row-last"),
        pytest.param(lambda: DataFrame({}, index=[10]), "none", [10], id="1-row-none"),
        pytest.param(lambda: DataFrame({}, index=[10, 20, 30]), "first", [10], id="3-rows-first"),
        pytest.param(lambda: DataFrame({}, index=[10, 20, 30]), "last", [30], id="3-rows-last"),
        pytest.param(lambda: DataFrame({}, index=[10, 20, 30]), "none", [], id="3-rows-none"),
    ],
)
def test_zero_column_drop_duplicates_all_keep_modes_consistent_with_duplicated(
    make_df, keep, expected_index
):
    df = make_df()
    out = df.drop_duplicates(keep=keep)
    dup = df.duplicated(keep=keep).to_list()
    kept_from_duplicated = [
        label for label, is_dup in zip(df.index.tolist(), dup) if not is_dup
    ]

    assert out.shape == (len(expected_index), 0)
    assert out.columns == []
    assert out.index.tolist() == expected_index
    assert out.index.tolist() == kept_from_duplicated


# --- CD-I1: DataFrame.iat.__setitem__ reentrant mutation via key.__index__ -----


def _mutate_df(df: DataFrame, kind: str) -> None:
    if kind == "append":
        df.append({"a": 3.0, "b": 30.0})
    elif kind == "setitem":
        df["a"] = [9.0, 8.0]
    else:
        raise AssertionError(f"unknown mutator: {kind}")


class _MutateThenReturnKey:
    def __init__(self, mutate, index: int = 0) -> None:
        self._mutate = mutate
        self._index = index

    def __index__(self) -> int:
        self._mutate()
        return self._index


class _MutateThenRaiseKey:
    def __init__(self, mutate) -> None:
        self._mutate = mutate

    def __index__(self) -> int:
        self._mutate()
        raise ValueError("reentrant mutation escaped borrow guard")


@pytest.mark.parametrize("axis", ["row", "col"])
@pytest.mark.parametrize("mutator", ["append", "setitem"])
def test_dataframe_iat_setitem_blocks_reentrant_mutation_on_return_key(axis, mutator):
    df = DataFrame({"a": [1.0, 2.0], "b": [10.0, 20.0]})
    key = _MutateThenReturnKey(lambda: _mutate_df(df, mutator), index=0)

    with pytest.raises(RuntimeError, match=r"^Already borrowed$"):
        if axis == "row":
            df.iat[key, 0] = 99.0
        else:
            df.iat[0, key] = 99.0

    assert df.shape == (2, 2)
    assert df.columns == ["a", "b"]
    assert df["a"].to_list() == [1.0, 2.0]
    assert df["b"].to_list() == [10.0, 20.0]

    # Borrow must be cleanly released after rejection.
    df.iat[0, 0] = 42.0
    assert df["a"].to_list() == [42.0, 2.0]


@pytest.mark.parametrize("axis", ["row", "col"])
@pytest.mark.parametrize("mutator", ["append", "setitem"])
def test_dataframe_iat_setitem_blocks_reentrant_mutation_on_raising_key(axis, mutator):
    df = DataFrame({"a": [1.0, 2.0], "b": [10.0, 20.0]})
    key = _MutateThenRaiseKey(lambda: _mutate_df(df, mutator))

    with pytest.raises(RuntimeError, match=r"^Already borrowed$"):
        if axis == "row":
            df.iat[key, 0] = 99.0
        else:
            df.iat[0, key] = 99.0

    assert df.shape == (2, 2)
    assert df.columns == ["a", "b"]
    assert df["a"].to_list() == [1.0, 2.0]
    assert df["b"].to_list() == [10.0, 20.0]


@pytest.mark.parametrize("raise_after", [False, True])
def test_series_iat_setitem_reentrant_mutation_baseline(raise_after):
    series = DataFrame({"a": [1.0, 2.0]})["a"]

    def mutate() -> None:
        series[0] = 9.0

    key = _MutateThenRaiseKey(mutate) if raise_after else _MutateThenReturnKey(mutate, index=0)

    with pytest.raises(RuntimeError, match=r"^Already borrowed$"):
        series.iat[key] = 99.0

    assert series.to_list() == [1.0, 2.0]


# --- CD-I1 sibling accessors: DataFrameIat/SeriesIat/DataFrameAt ---------------


@pytest.mark.parametrize("axis", ["row", "col"])
@pytest.mark.parametrize("mutator", ["append", "setitem"])
@pytest.mark.parametrize("raise_after", [False, True])
def test_dataframe_iat_getitem_blocks_reentrant_mutation(axis, mutator, raise_after):
    df = DataFrame({"a": [1.0, 2.0], "b": [10.0, 20.0]})
    mutate = lambda: _mutate_df(df, mutator)
    key = _MutateThenRaiseKey(mutate) if raise_after else _MutateThenReturnKey(mutate, index=0)

    with pytest.raises(RuntimeError, match=r"^Already borrowed$"):
        if axis == "row":
            _ = df.iat[key, 0]
        else:
            _ = df.iat[0, key]

    assert df.shape == (2, 2)
    assert df.columns == ["a", "b"]
    assert df["a"].to_list() == [1.0, 2.0]
    assert df["b"].to_list() == [10.0, 20.0]


@pytest.mark.parametrize("raise_after", [False, True])
def test_series_iat_getitem_blocks_reentrant_mutation(raise_after):
    series = DataFrame({"a": [1.0, 2.0]})["a"]

    def mutate() -> None:
        series[0] = 9.0

    key = _MutateThenRaiseKey(mutate) if raise_after else _MutateThenReturnKey(mutate, index=0)

    with pytest.raises(RuntimeError, match=r"^Already borrowed$"):
        _ = series.iat[key]

    assert series.to_list() == [1.0, 2.0]


class _MutatingDatetimeLabel(datetime):
    """`datetime` subclass whose `utcoffset()` attempts reentrant mutation."""

    def __new__(cls, *args, mutate, raise_after: bool = False, **kwargs):
        obj = super().__new__(cls, *args, **kwargs)
        obj._mutate = mutate
        obj._raise_after = raise_after
        return obj

    def utcoffset(self):
        self._mutate()
        if self._raise_after:
            raise ValueError("reentrant mutation escaped borrow guard")
        return timedelta(0)


def _make_datetime_frame_and_mutator(mutator: str):
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    t1 = datetime(2026, 1, 2, tzinfo=timezone.utc)
    t2 = datetime(2026, 1, 3, tzinfo=timezone.utc)
    df = DataFrame({"a": [1.0, 2.0], "b": [10.0, 20.0]}, index=[t0, t1])
    if mutator == "append":
        extra = DataFrame({"a": [3.0], "b": [30.0]}, index=[t2])
        mutate = lambda: df.append(extra)
    elif mutator == "setitem":
        mutate = lambda: df.__setitem__("a", [9.0, 8.0])
    else:
        raise AssertionError(f"unknown mutator: {mutator}")
    return df, t0, mutate


@pytest.mark.parametrize("mutator", ["append", "setitem"])
@pytest.mark.parametrize("raise_after", [False, True])
def test_dataframe_at_getitem_blocks_reentrant_mutation(mutator, raise_after):
    df, _, mutate = _make_datetime_frame_and_mutator(mutator)
    key = _MutatingDatetimeLabel(
        2026, 1, 1, tzinfo=timezone.utc, mutate=mutate, raise_after=raise_after
    )

    with pytest.raises(RuntimeError, match=r"^Already borrowed$"):
        _ = df.at[key, "a"]

    assert df.shape == (2, 2)
    assert df.columns == ["a", "b"]
    assert df["a"].to_list() == [1.0, 2.0]
    assert df["b"].to_list() == [10.0, 20.0]


@pytest.mark.parametrize("mutator", ["append", "setitem"])
@pytest.mark.parametrize("raise_after", [False, True])
def test_dataframe_at_setitem_blocks_reentrant_mutation(mutator, raise_after):
    df, t0, mutate = _make_datetime_frame_and_mutator(mutator)
    key = _MutatingDatetimeLabel(
        2026, 1, 1, tzinfo=timezone.utc, mutate=mutate, raise_after=raise_after
    )

    with pytest.raises(RuntimeError, match=r"^Already borrowed$"):
        df.at[key, "a"] = 99.0

    assert df.shape == (2, 2)
    assert df.columns == ["a", "b"]
    assert df["a"].to_list() == [1.0, 2.0]
    assert df["b"].to_list() == [10.0, 20.0]

    # Borrow must be cleanly released after rejection.
    df.at[t0, "a"] = 42.0
    assert df["a"].to_list() == [42.0, 2.0]


# --- CD-I2: DataFrame.__getitem__ read-only callbacks in mask / column keys ----


class _ReadOnlyMaskIter:
    """Custom sequence whose `__iter__` performs read-only accesses on `df`."""

    def __init__(self, df: DataFrame, flags: list[bool]) -> None:
        self._df = df
        self._flags = flags
        self.observed: list[tuple[int, list[str], float]] = []

    def __len__(self) -> int:
        return len(self._flags)

    def __getitem__(self, idx: int) -> bool:
        return self._flags[idx]

    def __iter__(self):
        self.observed.append((len(self._df), self._df.columns, float(self._df.iloc[0, 0])))
        return iter(self._flags)


class _ReadOnlyMaskGetItem:
    """Custom sequence iterated via `__getitem__` while reading `df`."""

    def __init__(self, df: DataFrame) -> None:
        self._df = df
        self.observed: list[tuple[int, list[str], float]] = []

    def __len__(self) -> int:
        return len(self._df)

    def __getitem__(self, idx: int) -> bool:
        n = len(self._df)
        if idx < 0 or idx >= n:
            raise IndexError(idx)
        val = float(self._df.iloc[idx, 0])
        self.observed.append((n, self._df.columns, val))
        return bool(val != 2.0)


class _ReadOnlyMaskLenAndIter:
    """Custom sequence reading `df` in both `__len__` and `__iter__`."""

    def __init__(self, df: DataFrame) -> None:
        self._df = df
        self.observed: list[tuple[int, list[str]]] = []

    def __len__(self) -> int:
        return len(self._df)

    def __getitem__(self, idx: int) -> bool:
        return bool(self._df.iloc[idx, 0] > 1.5)

    def __iter__(self):
        n = len(self._df)
        self.observed.append((n, self._df.columns))
        return (bool(self._df.iloc[i, 0] > 1.5) for i in range(n))


@pytest.mark.parametrize("mask_kind", ["iter", "getitem", "len_and_iter"])
def test_dataframe_getitem_bool_mask_allows_readonly_callbacks(mask_kind):
    df = DataFrame(
        {"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0]},
        index=[100, 200, 300],
    )

    def build_mask():
        if mask_kind == "iter":
            return _ReadOnlyMaskIter(df, [True, False, True])
        if mask_kind == "getitem":
            return _ReadOnlyMaskGetItem(df)
        return _ReadOnlyMaskLenAndIter(df)

    mask_getitem = build_mask()
    out = df[mask_getitem]
    expected_iloc = df.iloc[build_mask()]
    expected_loc = df.loc[build_mask()]

    assert mask_getitem.observed
    assert out.equals(expected_iloc)
    assert out.equals(expected_loc)


class _ReadOnlyColumnsIter:
    """Reusable custom column sequence reading `df` inside `__iter__`."""

    def __init__(self, df: DataFrame, cols: list[str]) -> None:
        self._df = df
        self._cols = cols
        self.observed: list[tuple[int, list[str], float]] = []

    def __len__(self) -> int:
        return len(self._cols)

    def __getitem__(self, idx: int) -> str:
        return self._cols[idx]

    def __iter__(self):
        self.observed.append((len(self._df), self._df.columns, float(self._df.iloc[0, 0])))
        return iter(self._cols)


class _ReadOnlyColumnsGetItem:
    """Reusable custom column sequence iterated via `__getitem__` while reading `df`."""

    def __init__(self, df: DataFrame, cols: list[str]) -> None:
        self._df = df
        self._cols = cols
        self.observed: list[tuple[int, list[str], float]] = []

    def __len__(self) -> int:
        return len(self._cols)

    def __getitem__(self, idx: int) -> str:
        if idx < 0 or idx >= len(self._cols):
            raise IndexError(idx)
        self.observed.append((len(self._df), self._df.columns, float(self._df.iloc[0, 0])))
        return self._cols[idx]


@pytest.mark.parametrize("seq_kind", ["iter", "getitem"])
def test_dataframe_getitem_column_sequence_allows_readonly_callbacks(seq_kind):
    df = DataFrame(
        {"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0], "c": [100.0, 200.0, 300.0]},
        index=[10, 20, 30],
    )
    cols = (
        _ReadOnlyColumnsIter(df, ["c", "a"])
        if seq_kind == "iter"
        else _ReadOnlyColumnsGetItem(df, ["c", "a"])
    )

    out = df[cols]

    assert cols.observed
    assert all(entry == (3, ["a", "b", "c"], 1.0) for entry in cols.observed)
    assert out.columns == ["c", "a"]
    assert out.equals(df[["c", "a"]])
