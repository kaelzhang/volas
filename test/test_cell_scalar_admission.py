"""Exact NumPy datetime comparisons and source-type admission for cells."""

import datetime
import operator
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from volas import NA, DataFrame, DTypeError, Timestamp, to_datetime


@pytest.mark.parametrize("unit,raw", [
    ("D", [193579, -135140, 19723]),
    ("Y", [530, -370, 54]),
    ("M", [6360, -4440, 648]),
    ("s", [1704067200 + (1 << 55), -1, 1704067200]),
    ("2D", [100000, -100000, 9861]),
])
def test_timestamp_compares_numpy_datetimes_by_exact_instant(unit, raw):
    dtype = np.dtype(f"datetime64[{unit}]")
    third = raw[2]
    ts = Timestamp("2024-01-01") if unit != "2D" else Timestamp("2023-12-31")
    values = np.array([raw[0], raw[1], third, -(1 << 63)], dtype=dtype.newbyteorder("S"))
    dates = values.reshape(2, 2)[:, ::-1]
    for compare, expected in [
        (operator.lt, [True, False, False, False]),
        (operator.le, [True, False, True, False]),
        (operator.eq, [False, False, True, False]),
        (operator.ne, [True, True, False, True]),
        (operator.gt, [False, True, False, False]),
        (operator.ge, [False, True, True, False]),
    ]:
        want = np.array(expected).reshape(2, 2)[:, ::-1]
        np.testing.assert_array_equal(compare(ts, dates), want)
        for raw_value, answer in zip(values[:3], expected, strict=False):
            assert bool(compare(ts, raw_value)) is answer
    np.testing.assert_array_equal(dates > ts, ts < dates)
    assert bool(values[0] > ts)
    assert (ts < np.array(values[0], dtype=dtype)).shape == ()


@pytest.mark.parametrize("unit", ["ps", "fs", "as", "3ps"])
def test_timestamp_compares_fractional_nanoseconds_on_both_sides_of_epoch(unit):
    dates = np.array([-1, 0, 1, -(1 << 63)], dtype=f"datetime64[{unit}]")
    ts = Timestamp(0)
    assert (ts < dates).tolist() == [False, False, True, False]
    assert (ts > dates).tolist() == [True, False, False, False]
    assert (ts == dates).tolist() == [False, True, False, False]
    assert ts < dates[2]
    assert ts > dates[0]
    assert Timestamp(-1) < dates[0]


@pytest.mark.parametrize("entry", ["iat", "at", "iloc", "loc", "series-set", "row-mask", "cell-mask", "append"])
def test_datetime_cell_writes_reject_integer_epoch(entry):
    df = DataFrame({"x": [Timestamp("2024-01-01")]})
    series = df["x"]
    with pytest.raises(TypeError):
        write_cell(entry, df, series, np.int64(0))
    assert series.to_list() == [Timestamp("2024-01-01", tz="UTC")]
    assert df["x"].to_list() == series.to_list()


@pytest.mark.parametrize("compare", [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge])
def test_datetime_series_comparison_rejects_bare_integer(compare):
    with pytest.raises(TypeError):
        compare(to_datetime(["1970-01-01", None]), 0)


@pytest.mark.parametrize("compare", [operator.eq, operator.ne])
def test_datetime_frame_comparison_rejects_bare_integer(compare):
    with pytest.raises(TypeError):
        compare(DataFrame({"x": [0], "t": [Timestamp(0)]}), 0)


def test_datetime_replace_and_fill_use_datetime_cell_admission():
    series = to_datetime(["1970-01-01", None])
    with pytest.raises(TypeError):
        series.replace("1970-01-01", 0)
    with pytest.raises(TypeError, match="fill for a datetime column"):
        series.fillna(0)
    assert series.replace(0, "2024-01-01").equals(series)
    with pytest.raises(DTypeError):
        series.isin([0])
    filled = series.fillna(np.datetime64("2024-01-01"))
    assert filled.to_list() == [Timestamp(0, tz="UTC"), Timestamp("2024-01-01", tz="UTC")]


def write_cell(entry, df, series, value):
    match entry:
        case "iat":
            df.iat[0, 0] = value
        case "at":
            df.at[0, "x"] = value
        case "iloc":
            df.iloc[0, 0] = value
        case "loc":
            df.loc[0, "x"] = value
        case "series-set":
            series[0] = value
        case "row-mask":
            df[[True] * len(df)] = value
        case "cell-mask":
            df[df.notna()] = value
        case "append":
            df.append({"x": value})


@pytest.mark.parametrize("entry", ["iat", "at", "iloc", "loc", "series-set", "row-mask", "cell-mask", "append"])
@pytest.mark.parametrize("value", [
    Decimal(2**53 + 1),
    np.complex128(1 + 2j),
    np.timedelta64(7, "ns"),
    np.datetime64(7, "ns"),
    np.complex128(complex(float("nan"), 2)),
])
def test_scalar_writes_reject_unsupported_sources_before_conversion(entry, value):
    df = DataFrame({"x": [2**53]})
    series = df["x"]
    with pytest.raises(TypeError):
        write_cell(entry, df, series, value)
    assert series.to_list() == [2**53]
    assert df["x"].to_list() == [2**53]
    assert df.index.tolist() == [0]


@pytest.mark.parametrize("value", [Decimal(2**53 + 1), np.complex128(1 + 2j), np.timedelta64(7, "ns")])
@pytest.mark.parametrize("entry", [
    "frame-compare", "series-compare", "arithmetic", "logical",
    "replace-match", "replace-value", "frame-replace-match", "frame-replace-value",
    "series-fillna", "series-where", "series-mask", "frame-fillna", "frame-where", "frame-mask",
])
def test_scalar_operands_reject_unsupported_sources_before_conversion(entry, value):
    df = DataFrame({"x": [2**53, NA]})
    series = df["x"]
    operation = {
        "frame-compare": lambda: df == value,
        "series-compare": lambda: series == value,
        "arithmetic": lambda: series + value,
        "logical": lambda: series.notna() & value,
        "replace-match": lambda: series.replace(value, 0),
        "replace-value": lambda: series.replace(2**53, value),
        "frame-replace-match": lambda: df.replace(value, 0),
        "frame-replace-value": lambda: df.replace(2**53, value),
        "series-fillna": lambda: series.fillna(value),
        "series-where": lambda: series.where(series.notna(), value),
        "series-mask": lambda: series.mask(series.isna(), value),
        "frame-fillna": lambda: df.fillna(value),
        "frame-where": lambda: df.where(df.notna(), value),
        "frame-mask": lambda: df.mask(df.isna(), value),
    }
    with pytest.raises(TypeError):
        operation[entry]()
    assert df["x"].to_list() == [2**53, NA]


@pytest.mark.parametrize("label", [Decimal(2**53 + 1), float(2**53), True, np.timedelta64(7, "ns")])
def test_dict_append_rejects_non_integer_labels_without_replacing_last_row(label):
    df = DataFrame({"id": [2**53], "x": [1]}).set_index("id")
    with pytest.raises(TypeError):
        df.append({"id": label, "x": 2})
    assert df.index.tolist() == [2**53]
    assert df["x"].to_list() == [1]


def test_dict_append_uses_lossless_integer_label_protocol():
    class Label:
        def __index__(self):
            return 2**53 + 1

    df = DataFrame({"id": [2**53], "x": [1]}).set_index("id")
    df.append({"id": Label(), "x": 2})
    df.append({"id": np.array(2**53 + 2), "x": 3})
    assert df.index.tolist() == [2**53, 2**53 + 1, 2**53 + 2]
    assert df["x"].to_list() == [1, 2, 3]


def test_datetime_cell_writes_accept_instants_and_datetime_text():
    df = DataFrame({"x": [Timestamp(0)]})
    df.iat[0, 0] = datetime.date(2024, 1, 1)
    df.append({"x": np.datetime64("2024-01-02")})
    df.loc[1, "x"] = "2024-01-03"
    assert df["x"].to_list() == [Timestamp(day, tz="UTC") for day in ("2024-01-01", "2024-01-03")]


@pytest.mark.parametrize("value", [
    Decimal("NaN"),
    np.array(Decimal(2**53 + 1), dtype=object),
    np.array(1 + 2j),
    np.array(np.timedelta64(7, "ns")),
    np.array(np.datetime64(7, "ns")),
])
def test_scalar_admission_rejects_wrapped_or_missing_looking_unsupported_sources(value):
    df = DataFrame({"x": [1]})
    with pytest.raises(TypeError):
        df.iat[0, 0] = value
    assert df["x"].to_list() == [1]


@pytest.mark.parametrize("value", [np.complex128(complex(float("nan"), 2)), Decimal("NaN")])
@pytest.mark.parametrize("original", [True, "price", Timestamp(0)])
def test_unsupported_scalars_cannot_enter_non_numeric_cells_as_missing(original, value):
    df = DataFrame({"x": [original]})
    before = df["x"].to_list()
    with pytest.raises(TypeError):
        df.iat[0, 0] = value
    assert df["x"].to_list() == before


def test_timestamp_comparison_does_not_expand_the_datetime_storage_range():
    too_far = np.datetime64("2500-01-01", "D")
    assert Timestamp("2024-01-01") < too_far
    with pytest.raises(OverflowError):
        Timestamp(too_far)
    with pytest.raises(OverflowError):
        DataFrame({"x": [too_far]})
    with pytest.raises(OverflowError):
        to_datetime(["2024-01-01"]).replace(too_far, Timestamp(0))


def test_datetime_cell_admission_requires_an_instant_or_text():
    class Epoch:
        dtype = np.dtype("datetime64[ns]")

        def __index__(self):
            return 0

    df = DataFrame({"x": [Timestamp("2024-01-01")]})
    with pytest.raises(TypeError):
        df.iat[0, 0] = Epoch()
    assert df["x"].to_list() == [Timestamp("2024-01-01", tz="UTC")]


def test_missing_numpy_datetime_array_compares_as_missing():
    ts = Timestamp(0)
    dates = np.array(["NaT", "NaT"], dtype="datetime64")
    assert (ts != dates).tolist() == [True, True]
    assert (ts < dates).tolist() == [False, False]
    assert (ts == np.empty((0, 2), dtype="datetime64")).shape == (0, 2)


def test_scalar_admission_rejects_nested_array_payload():
    array = np.empty((), dtype=object)
    array[()] = np.array(1.0)
    df = DataFrame({"x": [0]})
    with pytest.raises(TypeError):
        df.iat[0, 0] = array
    assert df["x"].to_list() == [0]


def test_masked_scalar_has_no_source_value_to_admit():
    df = DataFrame({"x": [7]})
    df.iat[0, 0] = np.ma.array(Decimal("NaN"), dtype=object, mask=True)
    assert df["x"].to_list() == [NA]


def test_replace_checks_replacement_source_even_without_a_match():
    df = DataFrame({"x": [1]})
    with pytest.raises(TypeError, match="Decimal"):
        df.replace(0, Decimal(2**53 + 1))
    assert df["x"].to_list() == [1]


class _CountedNumber:
    """A float-protocol number that counts how often its source type is read and how
    often it is converted.

    Classifying a cell operand looks up its `dtype` once, so `reads` is how many times
    the operand was classified; `conversions` counts its `__float__` calls, a fixed
    number for every cell built from it.
    """

    def __init__(self, value):
        self.value = value
        self.reads = 0
        self.conversions = 0

    @property
    def dtype(self):
        self.reads += 1
        return None

    def __float__(self):
        self.conversions += 1
        return self.value


def test_frame_replace_classifies_its_operands_once_for_every_column():
    # Three float columns: 1.0 matches in each one, so every column is replaced.
    df = DataFrame({"a": [1.0, 2.0], "b": [1.0, 3.0], "c": [4.0, 1.0]})
    old, new = _CountedNumber(1.0), _CountedNumber(9.0)
    out = df.replace(old, new)
    assert [out[name].to_list() for name in "abc"] == [[9.0, 2.0], [9.0, 3.0], [4.0, 9.0]]
    assert (old.reads, new.reads) == (1, 1)


def _conversions_of_one_replaced_column(values):
    old, new = _CountedNumber(1.0), _CountedNumber(9.0)
    DataFrame({"x": values})["x"].replace(old, new)
    return old.conversions, new.conversions


def test_frame_replace_builds_its_cells_once_per_column_dtype():
    # Two float64 and two int64 columns with 1 in each, so every column is replaced:
    # the cell 1 matches and the cell 9 writes are built once for float64 and once for
    # int64, and the budget and the replacement share them — the conversions of one
    # replaced float64 column plus those of one replaced int64 column, never one build
    # per column and phase.
    df = DataFrame({"a": [1.0, 2.0], "b": [3.0, 1.0], "i": [1, 2], "j": [2, 1]})
    old, new = _CountedNumber(1.0), _CountedNumber(9.0)
    out = df.replace(old, new)
    assert [out[name].to_list() for name in "abij"] == [[9.0, 2.0], [3.0, 9.0], [9, 2], [2, 9]]
    float_old, float_new = _conversions_of_one_replaced_column([1.0, 2.0])
    int_old, int_new = _conversions_of_one_replaced_column([1, 2])
    assert float_old > 0 and int_old > 0
    assert (old.conversions, new.conversions) == (float_old + int_old, float_new + int_new)


def test_missing_type_name_does_not_admit_a_decimal_subclass():
    class NAType(Decimal):
        pass

    df = DataFrame({"x": [1]})
    with pytest.raises(TypeError, match="Decimal"):
        df.iat[0, 0] = NAType("NaN")
    assert df["x"].to_list() == [1]


def test_timestamp_does_not_equal_a_wraparound_second_count():
    ts = Timestamp("2024-01-01")
    count = ts.value // 10**9 + (1 << 55)
    dates = np.array([count], dtype="datetime64[s]")
    assert (ts == dates).tolist() == [False]
    assert (ts != dates).tolist() == [True]


def test_zero_dimensional_object_uses_its_scalar_without_rounding():
    exact = 2**53 + 1
    wrapped = np.array(exact, dtype=object)
    df = DataFrame({"x": [2**53, NA]})
    series = df["x"]
    compared = series == wrapped
    assert compared.dtype == "bool" and compared.to_list() == [False, NA]
    assert series.fillna(wrapped).to_list() == [2**53, exact]
    df.iat[0, 0] = wrapped
    assert df["x"].to_list() == [exact, NA]


def test_column_list_reads_zero_dimensional_object_payload_without_rounding():
    exact = 2**53 + 1
    df = DataFrame({"x": [np.array(exact, dtype=object)]})
    assert df.dtypes["x"] == "int64"
    assert df["x"].to_list() == [exact]


def test_comparison_rejects_scalars_of_an_incompatible_kind():
    with pytest.raises(TypeError, match="cannot compare a str column"):
        operator.eq(DataFrame({"x": ["a"]})["x"], 1)
    with pytest.raises(TypeError, match="unsupported operand for a comparison"):
        operator.eq(DataFrame({"x": [1]})["x"], object())


def test_scalar_logic_preserves_kleene_missing_and_rejects_integer_mixing():
    s = DataFrame({"x": [True, False]})["x"]
    assert (s & None).to_list() == [NA, False]
    with pytest.raises(TypeError, match="bitwise operands require boolean or integer dtype"):
        s & np.float32(1)
    with pytest.raises(TypeError, match="convert explicitly"):
        s & np.int32(1)
    with pytest.raises(TypeError, match="unsupported operand for a Series logical op"):
        s & object()


def test_pandas_na_is_admitted_as_missing():
    df = DataFrame({"x": [1]})
    df.iat[0, 0] = pd.NA
    assert df["x"].to_list() == [NA]


def test_dict_append_keeps_string_labels_and_bool_numeric_values():
    df = DataFrame({"id": ["first"], "x": [0]}).set_index("id")
    df.append({"id": "second", "x": True})
    assert df.index.tolist() == ["first", "second"]
    assert df["x"].to_list() == [0, 1]


COMPARISONS = [
    (operator.lt, operator.gt, [False, True]),
    (operator.le, operator.ge, [True, True]),
    (operator.eq, operator.eq, [True, False]),
    (operator.ne, operator.ne, [False, True]),
    (operator.gt, operator.lt, [False, False]),
    (operator.ge, operator.le, [True, False]),
]


@pytest.mark.parametrize("dtype", ["M8[s]", "M8[D]", "M8[Y]", ">M8[s]", "object"])
@pytest.mark.parametrize("compare,reflected,expected", COMPARISONS)
def test_timestamp_compares_numpy_datetime_matrices(dtype, compare, reflected, expected):
    ts = Timestamp("2020-01-01")
    cells = [["2020-01-01", "2021-01-01"]]
    if dtype == "object":
        cells = [[Timestamp(day) for day in cells[0]]]
    dates = np.array(cells, dtype=dtype).view(np.matrix)
    for result in (compare(ts, dates), reflected(dates, ts)):
        assert np.shape(result) == (1, 2)
        assert np.asarray(result).tolist() == [expected]


def write_operand(entry, df, series, value):
    match entry:
        case "frame-compare":
            df == value
        case "series-compare":
            series == value
        case "replace-match":
            series.replace(value, 0)
        case "replace-value":
            series.replace(series.to_list()[0], value)
        case "frame-replace-match":
            df.replace(value, 0)
        case "frame-replace-value":
            df.replace(series.to_list()[0], value)
        case "series-fillna":
            series.fillna(value)
        case "series-where":
            series.where(series.notna(), value)
        case "series-mask":
            series.mask(series.isna(), value)
        case "frame-fillna":
            df.fillna(value)
        case "frame-where":
            df.where(df.notna(), value)
        case "frame-mask":
            df.mask(df.isna(), value)
        case _:
            write_cell(entry, df, series, value)


class FloatIndex:
    def __index__(self):
        return 1.7


class InfIndex:
    def __index__(self):
        return float("inf")


class TextIndex:
    def __index__(self):
        return "12"


class Liar:
    def __float__(self):
        return 1e300

    def __eq__(self, other):
        return True

    __hash__ = None


class HostileIndex:
    def __index__(self):
        return Liar()


def test_hostile_index_result_claims_any_float():
    # what volas used to read from an `__index__` that returned this object
    assert float(Liar()) == 1e300
    assert Liar() == object()


def instance_only_index():
    value = type("InstanceIndex", (), {})()
    value.__index__ = lambda: 3
    return value


@pytest.mark.parametrize("dtype", ["float64", "float32", "int64"])
@pytest.mark.parametrize("make", [FloatIndex, InfIndex, TextIndex, HostileIndex, instance_only_index])
@pytest.mark.parametrize("entry", [
    "iat", "at", "iloc", "loc", "series-set", "row-mask", "cell-mask", "append",
    "frame-compare", "series-compare", "replace-match", "replace-value",
    "frame-replace-match", "frame-replace-value", "series-fillna", "series-where",
    "series-mask", "frame-fillna", "frame-where", "frame-mask",
])
def test_cell_scalars_use_the_python_integer_protocol(entry, make, dtype):
    if dtype == "int64":
        df = DataFrame({"x": [0, NA]})
    else:
        df = DataFrame({"x": np.ma.array([0.5, np.nan], dtype=dtype, mask=[False, True])})
    series = df["x"]
    before = cells(series)
    with pytest.raises(TypeError):
        write_operand(entry, df, series, make())
    assert cells(series) == before
    assert cells(df["x"]) == before
    assert df.index.tolist() == [0, 1]


@pytest.mark.parametrize("dtype", ["float64", "float32", "int64"])
def test_cell_scalars_admit_type_level_integer_protocol(dtype):
    class Three:
        def __index__(self):
            return 3

    df = DataFrame({"x": np.array([0, 1], dtype=dtype)})
    df.iat[0, 0] = Three()
    df.append({"x": Three()})
    assert df["x"].to_list() == [3, 1, 3]
    assert (df["x"] == Three()).to_list() == [True, False, True]


NATS = [pd.NaT, np.datetime64("NaT"), np.datetime64("NaT", "s"), np.datetime64("NaT", "ns")]
NAT_IDS = ["pandas", "numpy-generic", "numpy-s", "numpy-ns"]
NAT_WRITES = ["iat", "at", "iloc", "loc", "series-set", "row-mask", "cell-mask", "append", "broadcast"]
NAT_OPERANDS = [
    "construct", "isin", "replace-match", "replace-value", "frame-replace-match",
    "frame-replace-value", "series-fillna", "series-where", "series-mask",
    "frame-fillna", "frame-where", "frame-mask",
]


def nat_outcome(entry, original, value):
    df = DataFrame({"x": [original, None]})
    series = df["x"]
    first = original
    operation = {
        "broadcast": lambda: df.__setitem__("x", value),
        "construct": lambda: DataFrame({"x": [first, value]}),
        "isin": lambda: series.isin([value]),
        "replace-match": lambda: series.replace(value, first),
        "replace-value": lambda: series.replace(first, value),
        "frame-replace-match": lambda: df.replace(value, first),
        "frame-replace-value": lambda: df.replace(first, value),
        "series-fillna": lambda: series.fillna(value),
        "series-where": lambda: series.where(series.isna(), value),
        "series-mask": lambda: series.mask(series.notna(), value),
        "frame-fillna": lambda: df.fillna(value),
        "frame-where": lambda: df.where(df.isna(), value),
        "frame-mask": lambda: df.mask(df.notna(), value),
    }.get(entry, lambda: write_cell(entry, df, series, value))
    result = operation()
    if isinstance(result, DataFrame):
        result = result["x"]
    if result is not None:
        result = cells(result)
    return [result, cells(series), cells(df["x"]), df.index.tolist()]


def cells(series):
    return [repr(value) for value in series.to_list()]


@pytest.mark.parametrize("nat", NATS, ids=NAT_IDS)
@pytest.mark.parametrize("original", [Timestamp("2024-01-01"), 1.5, 7, "a", True], ids=["datetime", "float", "int", "str", "bool"])
@pytest.mark.parametrize("entry", NAT_WRITES + NAT_OPERANDS)
def test_nat_scalars_are_missing_cells(entry, original, nat):
    if not isinstance(original, Timestamp) and entry != "broadcast":
        with pytest.raises(DTypeError):
            nat_outcome(entry, original, nat)
        return
    outcome = nat_outcome(entry, original, nat)
    if entry == "broadcast":
        # a NaT is a missing cell of the datetime kind: the new column is datetime
        assert outcome[2] == [repr(NA)] * 2
        return
    assert outcome == nat_outcome(entry, original, None)
    if entry in NAT_WRITES:
        written = outcome[1] if entry == "series-set" else outcome[2]
        assert written[-1 if entry == "append" else 0] == repr(NA)


@pytest.mark.parametrize("nat", NATS, ids=NAT_IDS)
@pytest.mark.parametrize("compare", [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge])
def test_nat_comparisons_produce_nullable_booleans(compare, nat):
    df = DataFrame({"x": [Timestamp("2024-01-01"), None]})
    # a DataFrame has only the equality operators
    for operand in (df, df["x"]) if compare in (operator.eq, operator.ne) else (df["x"],):
        result = compare(operand, nat)
        cells = result["x"] if isinstance(result, DataFrame) else result
        assert cells.dtype == "bool"
        assert cells.to_list() == [NA, NA]


def test_exported_nat_writes_back_as_missing():
    source = DataFrame({"x": [Timestamp("2024-01-01"), None]})
    exported = [source["x"].to_numpy()[1], source.to_pandas()["x"].iloc[1]]
    assert np.isnat(exported[0]) and exported[1] is pd.NaT
    for nat in exported:
        df = DataFrame({"x": [Timestamp("2024-01-01"), Timestamp("2024-01-02")]})
        df.iat[1, 0] = nat
        df.append({"x": nat})
        assert df["x"].to_list() == [Timestamp("2024-01-01", tz="UTC"), NA, NA]
        assert DataFrame({"x": [Timestamp("2024-01-01"), nat]})["x"].to_list() == source["x"].to_list()


@pytest.mark.parametrize("nat", NATS, ids=NAT_IDS)
def test_nat_infers_a_datetime_column(nat):
    df = DataFrame({"x": [1, 2]})
    df["x"] = nat
    assert df.dtypes["x"] == "datetime64[ns]"
    assert df["x"].to_list() == [NA, NA]
    for cells in ([nat], [None, nat], [nat, Timestamp(0)], [nat, NA], [pd.NA, nat]):
        column = DataFrame({"x": cells})["x"]
        assert column.dtype == "datetime64[ns]"
        assert column.isna().to_list() == [not isinstance(cell, Timestamp) for cell in cells]
    with pytest.raises(DTypeError):
        DataFrame({"x": [1, nat]})
    assert DataFrame({"x": [NA, NA]}).dtypes["x"] == "float64"


@pytest.mark.parametrize("missing", [None, NA, pd.NA])
def test_list_missing_symbols_decide_no_dtype(missing):
    assert DataFrame({"x": [Timestamp(0), missing]})["x"].to_list() == [Timestamp(0, tz="UTC"), NA]
    assert DataFrame({"x": [1, missing]})["x"].to_list() == [1, NA]
    assert DataFrame({"x": [missing, "a"]})["x"].to_list() == [NA, "a"]
    assert DataFrame({"x": [missing, missing]}).dtypes["x"] == "float64"


def test_timestamp_still_rejects_nat():
    for nat in NATS:
        with pytest.raises(ValueError, match="NaT"):
            Timestamp(nat)
