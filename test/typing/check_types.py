"""Positive static type checks for volas — the type checker is the oracle.

``assert_type(expr, T)`` makes mypy/pyright fail unless ``expr`` is inferred as exactly
``T``. These pin the dynamic, @overload-driven surfaces (getitem / exec / indexers).
Run under ``mypy --strict`` and ``pyright``; ``assert_type`` is a runtime no-op, so the
file also executes cleanly as a smoke test. Not collected by pytest (no ``test_`` name).
"""

from __future__ import annotations

import copy
import datetime
import zoneinfo
from collections.abc import Sequence
from typing import Any, Literal, assert_type

import numpy as np
import numpy.typing as npt

import volas
import volas_rs
from volas import DataFrame, Row, Series, Timestamp, TimeFrame
from volas_rs import NAType

df = DataFrame({"open": np.arange(10.0), "close": np.arange(10.0)})

# DataFrame.__getitem__ overloads: column/directive -> Series; mask/slice/list -> frame.
assert_type(df["close"], Series)
assert_type(df["ma:5"], Series)
assert_type(df[df["close"] > 1.0], DataFrame)
assert_type(df[5:9], DataFrame)
assert_type(df[["open", "close"]], DataFrame)

# exec returns a NumPy array, NOT a Series (the correction stubtest surfaced).
assert_type(df.exec("ma:5"), npt.NDArray[Any])

# Series surfaces
s = df["close"]
assert_type(s[0], float | int | bool | str | Timestamp | NAType | np.float64 | np.float32 | np.int64 | np.int32 | np.bool_)
assert_type(s[1:5], Series)
assert_type(s + 1, Series)
assert_type(s * 2.0, Series)
assert_type(s > 0.0, Series)
assert_type(~(s > 0.0), Series)
assert_type(s.mean(), float | np.float32 | np.float64 | NAType)
assert_type(s.min(), float | np.float32 | np.float64 | np.int64 | np.int32 | np.bool_ | str | Timestamp | NAType)
assert_type(s.shift(1), Series)
assert_type(s.sqrt(), Series)
assert_type(s.iloc[0], float | int | bool | str | Timestamp | NAType | np.float64 | np.float32 | np.int64 | np.int32 | np.bool_)
assert_type(s.to_numpy(), npt.NDArray[Any])
assert_type(s.round(np.int64(2)), Series)
assert_type(df.round(np.array(2)), DataFrame)

# indexers
label_ids: npt.NDArray[np.int64] = np.array([0, 1], dtype=np.int64)
assert_type(df.iloc[0], Row)
assert_type(df.loc[[0, 1]], DataFrame)
assert_type(df.loc[label_ids], DataFrame)
assert_type(df.loc[0], Row)
assert_type(s.loc[[0, 1]], Series)
assert_type(s.loc[(0, 1)], Series)
assert_type(s.loc[label_ids], Series)
assert_type(df.iloc[0:5], DataFrame)
assert_type(df.iat[0, 0], float | int | bool | str | Timestamp | NAType | np.float64 | np.float32 | np.int64 | np.int32 | np.bool_)

# misc precise returns
assert_type(df.copy(), DataFrame)
assert_type(df.shape, tuple[int, int])
assert_type(df.columns, list[str])
assert_type(df.head(), DataFrame)
assert_type(volas.read_csv("x.csv"), DataFrame)
assert_type(TimeFrame.m5, TimeFrame)  # preset is a TimeFrame instance, not a method

# Typed scalar fills accepted by where / mask / fillna: the
# widened stubs must accept a str / Timestamp / volas.NA / bool fill, not just a
# number — these calls work at runtime but previously failed mypy --strict.
mask = s > 0.0
assert_type(s.where(mask, "z"), Series)
assert_type(s.where(mask, Timestamp("2021-01-01")), Series)
assert_type(s.where(mask, volas.NA), Series)
assert_type(s.mask(mask, True), Series)
assert_type(s.fillna("z"), Series)
assert_type(s.fillna(volas.NA), Series)

fmask = df.isna()
assert_type(df.where(fmask, "z"), DataFrame)
assert_type(df.where(fmask, volas.NA), DataFrame)
assert_type(df.mask(fmask, 0), DataFrame)
assert_type(df.fillna("z"), DataFrame)
assert_type(df.fillna(volas.NA), DataFrame)
assert_type(s.fillna(None), Series)
assert_type(df.fillna(None), DataFrame)
assert_type(s.fillna(df["open"]), Series)

dates = volas.to_datetime(["2021-01-01", None])
dated_frame = DataFrame({"when": dates})
for instant in (datetime.datetime(2021, 1, 2), datetime.date(2021, 1, 2), np.datetime64("2021-01-02")):
    assert_type(dates.fillna(instant), Series)
    assert_type(dated_frame.fillna(instant), DataFrame)
    assert_type(dates.where(dates.notna(), instant), Series)
    assert_type(dates.mask(dates.isna(), instant), Series)
    assert_type(dated_frame.where(dated_frame.notna(), instant), DataFrame)
    assert_type(dated_frame.mask(dated_frame.isna(), instant), DataFrame)

assert_type(df.fill_into(np.empty(df.shape), columns=("open", "close")), None)
column_names: npt.NDArray[np.str_] = np.array(["open", "close"], dtype=np.str_)
assert_type(df.fill_into(np.empty(df.shape), columns=column_names), None)

# Directive facts have two distinct schemas, selected by columns=None vs a sequence.
command_facts = volas_rs._directive_facts("ema:2")
assert_type(command_facts["history"], Literal["window", "accumulating", "recursive"])
assert_type(command_facts["resume"], Literal["recompute", "rows", "step"])
assert_type(command_facts["accumulates"], bool)
assert_type(command_facts["position"], bool)
assert_type(command_facts["bare"], bool)
assert_type(volas_rs._directive_facts("ema:2", None, "ema:2")["bare"], bool)

bound_facts = volas_rs._directive_facts("ema:2+close", columns=["close"], shadow="EMA:02")
assert_type(bound_facts["lookback"], int)
assert_type(bound_facts["history_class"], Literal[1, 2, 3])
assert_type(bound_facts["shadows"], bool)
assert_type(volas_rs._directive_facts("ema:2+close", ("close",), None)["lookback"], int)
assert_type(volas_rs._directive_facts("1", columns=[])["history_class"], Literal[1, 2, 3])
assert_type(volas_rs._directive_facts("ema:2", shadow=None)["position"], bool)


def check_optional_fact_columns(columns: Sequence[str] | None) -> None:
    # A caller's optional schema must also resolve across both overloads.
    volas_rs._directive_facts("ema:2", columns, shadow=None)


# NumPy-delegated reduction arguments, negation and the single-column pandas export.
assert_type(s.std(ddof=0), float | np.float32 | np.float64 | NAType)
assert_type(s.sum(axis=0), float | np.float32 | np.float64 | np.int64 | NAType)
assert_type(s.any(axis=None), np.bool_ | NAType)
assert_type(s.sum(keepdims=False), float | np.float32 | np.float64 | np.int64 | NAType)
# A frame reduction: each column (axis=0, the default) or every cell (axis=None).
assert_type(df.sum(), Series)
assert_type(df.mean(axis=0), Series)
assert_type(df.sum(axis=None), float | np.float32 | np.float64 | np.int64 | NAType)
assert_type(df.prod(axis=None), float | np.float32 | np.float64 | np.int64 | NAType)
assert_type(df.mean(axis=None), float | np.float32 | np.float64 | NAType)
assert_type(df.var(axis=None), float | np.float32 | np.float64 | NAType)
assert_type(df.std(axis=None, ddof=0), float | np.float32 | np.float64 | NAType)
assert_type(df.sem(axis=None), float | np.float32 | np.float64 | NAType)
assert_type(df.skew(axis=None), float | np.float32 | np.float64 | NAType)
assert_type(df.kurt(axis=None), float | np.float32 | np.float64 | NAType)
assert_type(df.min(axis=None), float | np.float32 | np.float64 | np.int64 | np.int32 | np.bool_ | NAType)
assert_type(df.max(axis=None), float | np.float32 | np.float64 | np.int64 | np.int32 | np.bool_ | NAType)
assert_type(df.all(axis=None), np.bool_ | NAType)
assert_type(df.median(None), float | np.float32 | np.float64 | NAType)
assert_type(df.quantile(0.5, axis=0), Series)
assert_type(-s, Series)
assert_type(s.to_pandas(), Any)

# Timestamp arithmetic: a duration shifts it (from either side), another Timestamp
# gives their difference.
ts = Timestamp("2021-01-01")
assert_type(ts + datetime.timedelta(hours=1), Timestamp)
assert_type(ts - np.timedelta64(1, "s"), Timestamp)
assert_type(ts - ts, np.timedelta64)

# copy / deepcopy keep the class.
assert_type(copy.copy(df), DataFrame)
assert_type(copy.deepcopy(s), Series)


def check_zone_arguments(frame: DataFrame, zone: zoneinfo.ZoneInfo) -> None:
    # A zone is a name or a tzinfo, wherever one is taken.
    assert_type(frame.tz_localize(zone), DataFrame)
    assert_type(frame["close"].tz_convert("UTC"), Series)
    assert_type(volas.read_csv("x.csv", index_col=False, tz=zone), DataFrame)


def check_cell_writes(series: Series, when: datetime.datetime) -> None:
    # A Series cell takes every scalar a column holds (not executed: the column's
    # dtype decides at run time which of them it accepts).
    series[0] = 1.5
    series[0] = "z"
    series[0] = Timestamp("2021-01-01")
    series[0] = when
    series[0] = None
    series[0] = volas.NA
    series[0] = np.float32(1.5)
    series[0] = datetime.date(2021, 1, 1)
    series[0] = np.datetime64("2021-01-01")


def check_comparison_shapes(when: Timestamp, stamps: npt.NDArray[np.datetime64], series: Series) -> None:
    # A Timestamp compares element-wise with an array, defers to a Series, and gives
    # one bool against any other operand.
    assert_type(when < stamps, npt.NDArray[np.bool_])
    assert_type(when == stamps, npt.NDArray[np.bool_])
    assert_type(when >= series, Series)
    assert_type(when < Timestamp("2021-01-01"), bool)
    assert_type(when != Timestamp("2021-01-01"), bool)
    # between takes scalar, Series or array bounds
    assert_type(series.between(series, np.array([2.0])), Series)
    assert_type(series.between([0.0], 2), Series)


def check_period_keys(frame: DataFrame) -> None:
    # A year / month string on a DatetimeIndex selects its period's rows.
    assert_type(frame.loc["2024-01"], DataFrame | Row)
    assert_type(frame["close"].loc["2024-01"], Series | float | int | bool | str | Timestamp | NAType | np.float64 | np.float32 | np.int64 | np.int32 | np.bool_)


def check_directive_errors_are_value_errors(error: volas.DirectiveError) -> ValueError:
    return error


def check_volas_error_hierarchy(
    dtype_err: volas.DTypeError,
    unsupported_err: volas.UnsupportedDTypeError,
    oob_err: volas.OutOfBoundsError,
    prec_err: volas.PrecisionLossError,
    invalid_cast_err: volas.InvalidCastValueError,
    directive_err: volas.DirectiveError,
) -> tuple[TypeError, volas.DTypeError, OverflowError, ValueError, ValueError, volas.VolasError]:
    base: volas.VolasError = dtype_err
    base = unsupported_err
    base = oob_err
    base = prec_err
    base = invalid_cast_err
    base = directive_err
    return dtype_err, unsupported_err, oob_err, prec_err, invalid_cast_err, base
