"""Exact types and errors at scalar and sequence admission."""

from datetime import date, datetime, time, timedelta, tzinfo
from decimal import Decimal
import gc
import inspect
from pathlib import Path
import re
import tracemalloc
import warnings

import numpy as np
import pandas as pd
import pytest

import volas

from .common import BYTES_REFUSAL


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [("U5", "str"), (np.dtypes.StringDType(), "str"), ("int8", "int64"), ("int16", "int64")],
)
@pytest.mark.parametrize("masked", [False, True])
def test_empty_numpy_column_keeps_declared_dtype(dtype, expected, masked):
    values = np.array([], dtype=dtype)
    if masked:
        values = np.ma.array(values, mask=[])
    assert volas.DataFrame({"x": values})["x"].dtype == expected


@pytest.mark.parametrize(("dtype", "values"), [(np.dtype((np.bytes_, 4)), []), (np.dtype((np.void, 4)), []), (np.dtype((np.void, 4)), [b"1234"])])
def test_numpy_binary_dtype_has_no_column(dtype, values):
    with pytest.raises(TypeError) as refused:
        volas.DataFrame({"x": np.array(values, dtype=dtype)})
    assert re.fullmatch(BYTES_REFUSAL, str(refused.value))


def test_byte_memoryview_has_no_column():
    with pytest.raises(TypeError, match="bytes have no volas dtype"):
        volas.DataFrame({"x": memoryview(b"abc")})


@pytest.mark.parametrize("owner", ["series", "frame"])
@pytest.mark.parametrize("method", ["clip", "quantile", "ewm", "rolling", "expanding"])
@pytest.mark.parametrize(
    "invalid", [True, np.bool_(True), np.ma.array(0.5, mask=True), np.array([0.5]), np.array(True)],
    ids=["bool", "numpy-bool", "masked", "one-dimensional", "zero-dimensional-bool"],
)
def test_real_parameters_reject_non_scalars_and_bools_without_warning(owner, method, invalid):
    df = volas.DataFrame({"x": [1.0]})
    obj = df["x"] if owner == "series" else df
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError):
            if method == "clip":
                obj.clip(lower=invalid)
            elif method == "ewm":
                obj.ewm(alpha=invalid)
            elif method == "rolling":
                obj.rolling(1).quantile(invalid)
            elif method == "expanding":
                obj.expanding().quantile(invalid)
            else:
                obj.quantile(invalid)


_REAL_PARAMETERS = [
    ("quantile", "q", 0.25, 0.75, 2.0),
    ("rolling", "q", 0.25, 0.75, 2.0),
    ("expanding", "q", 0.25, 0.75, 2.0),
    ("ewm", "com", 1.0, 3.0, 4.0),
    ("ewm", "span", 3.0, 7.0, 4.0),
    ("ewm", "halflife", 1.0, 2.0, 4.0),
    ("ewm", "alpha", 0.5, 0.25, 4.0),
    ("clip", "lower", 0.25, 0.75, 0.25),
    ("clip", "upper", 0.25, 0.75, 0.25),
]


def _call_real_parameter(obj, method, arg, value):
    if method == "rolling":
        return obj.rolling(2).quantile(value)
    if method == "expanding":
        return obj.expanding().quantile(value)
    if method == "ewm":
        return obj.ewm(adjust=False, **{arg: value}).mean()
    return getattr(obj, method)(**{arg: value})


def _object_scalar(value):
    wrapped = np.empty((), dtype=object)
    wrapped[()] = value
    return wrapped


@pytest.mark.parametrize("owner", ["series", "frame"])
@pytest.mark.parametrize("method, arg", [(method, arg) for method, arg, *_ in _REAL_PARAMETERS])
@pytest.mark.parametrize("dtype", ["U", "S", "V", "StringDType"])
@pytest.mark.parametrize("size", [64 * 1024, 256 * 1024], ids=["64KiB", "256KiB"])
def test_real_parameter_rejects_array_dtype_with_constant_peak(owner, method, arg, dtype, size):
    df = volas.DataFrame({"x": [0.0, 8.0]})
    obj = df["x"] if owner == "series" else df
    if dtype == "V":
        value = np.zeros((), dtype=f"V{size}")
    elif dtype == "StringDType":
        value = np.array("a" * size, dtype=np.dtypes.StringDType())
    else:
        content = "a" * size if dtype == "U" else b"a" * size
        value = np.array(content, dtype=f"{dtype}{size}")

    gc.collect()
    with pytest.raises(TypeError):
        tracemalloc.start()
        try:
            _call_real_parameter(obj, method, arg, value)
        finally:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

    # Both sizes share a fixed allowance for call dispatch and the exception.
    assert peak < 8 * 1024, f"{dtype} with {size} bytes of payload peaked at {peak} bytes"


@pytest.mark.parametrize("dtype", [np.int32, np.uint64, object])
def test_real_parameter_admits_numeric_arrays_using_stored_dtype(dtype):
    class ArrayWithDtypeProperty(np.ndarray):
        @property
        def dtype(self):
            raise AssertionError("read the array's own dtype descriptor")

    value = np.array(1, dtype=dtype).view(ArrayWithDtypeProperty)
    with pytest.raises(AssertionError, match="own dtype descriptor"):
        value.dtype
    s = volas.DataFrame({"x": [0, 8]})["x"]
    assert s.quantile(value) == 8.0
    assert s.clip(lower=value).to_list() == [1, 8]


class _ComplexWithFloat(complex):
    def __float__(self):
        return 1.0


@pytest.mark.parametrize("owner", ["series", "frame"])
@pytest.mark.parametrize(
    ("method", "arg"), [(method, arg) for method, arg, *_ in _REAL_PARAMETERS],
)
@pytest.mark.parametrize(
    "value",
    [np.complex64(1 + 2j), np.complex128(1 + 2j), _ComplexWithFloat(1 + 2j),
     _object_scalar(True), _object_scalar(np.bool_(True)), _object_scalar(np.array([1.0])),
     _object_scalar(np.array(1.0)), np.ma.array(1.0, mask=True), np.timedelta64(1, "ns"),
     np.datetime64(1, "ns"), "1"],
    ids=["complex64", "complex128", "complex-with-float", "object-bool", "object-numpy-bool",
         "nested-vector", "nested-scalar-array", "masked", "timedelta", "datetime", "text"],
)
@pytest.mark.filterwarnings("error")
def test_real_parameter_classifies_the_unwrapped_scalar(owner, method, arg, value):
    # A real part of one is valid for every parameter and would hide the invalid type.
    if isinstance(value, _ComplexWithFloat):
        assert float(value) == 1.0
    df = volas.DataFrame({"x": [0.0, 8.0]})
    obj = df["x"] if owner == "series" else df
    match = "boolean clip bounds require boolean columns" if (
        method == "clip" and isinstance(value, np.ndarray) and value.dtype == object
        and isinstance(value.item(), (bool, np.bool_))
    ) else None
    with pytest.raises(TypeError, match=match):
        _call_real_parameter(obj, method, arg, value)


@pytest.mark.parametrize("owner", ["series", "frame"])
@pytest.mark.parametrize("method, arg", [(method, arg) for method, arg, *_ in _REAL_PARAMETERS])
@pytest.mark.parametrize("wrapped", [False, True], ids=["bare", "object-scalar"])
@pytest.mark.parametrize(
    "value",
    [date(2024, 1, 1), datetime(2024, 1, 1), time(1), timedelta(seconds=1),
     Decimal("1"), volas.Timestamp(0), volas.NA, pd.NaT, pd.NA,
     pd.Timestamp("2024-01-01"), pd.Timedelta(seconds=1), _object_scalar(None)],
    ids=["date", "datetime", "time", "timedelta", "decimal", "volas-timestamp",
         "volas-na", "pandas-nat", "pandas-na", "pandas-timestamp", "pandas-timedelta", "stored-none"],
)
@pytest.mark.filterwarnings("error")
def test_real_parameters_reject_temporal_decimal_and_missing_values(owner, method, arg, wrapped, value):
    df = volas.DataFrame({"x": [0.0, 8.0]})
    obj = df["x"] if owner == "series" else df
    match = "Decimal has no exact volas dtype" if isinstance(value, Decimal) else None
    with pytest.raises(TypeError, match=match):
        _call_real_parameter(obj, method, arg, _object_scalar(value) if wrapped else value)


@pytest.mark.parametrize("owner", ["series", "frame"])
@pytest.mark.parametrize("method, arg", [(method, arg) for method, arg, *_ in _REAL_PARAMETERS])
@pytest.mark.parametrize("wrapped", [False, True], ids=["bare", "object-scalar"])
@pytest.mark.parametrize("protocol", ["__index__", "__float__"])
@pytest.mark.parametrize(
    "base, args, attrs",
    [pytest.param(date, (2024, 1, 1), {}, id="date"),
     pytest.param(datetime, (2024, 1, 1), {}, id="datetime"),
     pytest.param(time, (1,), {}, id="time"),
     pytest.param(timedelta, (0, 1), {}, id="timedelta"),
     pytest.param(Decimal, ("1",), {}, id="decimal"),
     pytest.param(complex, (1, 2), {}, id="complex"),
     pytest.param(str, ("1",), {}, id="text"),
     pytest.param(list, ([1],), {}, id="list"),
     pytest.param(tuple, ([1],), {}, id="tuple"),
     pytest.param(object, (), {"dtype": np.dtype("complex128")}, id="declared-complex"),
     pytest.param(object, (), {"dtype": np.dtype("timedelta64[ns]")}, id="declared-timedelta"),
     pytest.param(type("NAType", (), {}), (), {}, id="na-type")],
)
@pytest.mark.filterwarnings("error")
def test_real_parameters_reject_non_real_types_before_numeric_hooks(owner, method, arg, wrapped, protocol, base, args, attrs):
    calls = []
    numeric_value = 1 if protocol == "__index__" else 1.0

    def convert(self):
        calls.append(protocol)
        return numeric_value

    value = type(base.__name__, (base,), {**attrs, protocol: convert})(*args)
    assert getattr(value, protocol)() == numeric_value
    assert calls == [protocol]
    calls.clear()

    df = volas.DataFrame({"x": [0.0, 8.0]})
    obj = df["x"] if owner == "series" else df
    real_input = _object_scalar(value) if wrapped else value
    if base.__name__ == "NAType":
        expected = _call_real_parameter(obj, method, arg, numeric_value)
        actual = _call_real_parameter(obj, method, arg, real_input)
        if hasattr(expected, "equals"):
            assert actual.equals(expected)
        else:
            assert actual == expected
        assert calls == [protocol]
        return
    match = "Decimal has no exact volas dtype" if base is Decimal else None
    with pytest.raises(TypeError, match=match):
        _call_real_parameter(obj, method, arg, real_input)
    assert calls == []


@pytest.mark.parametrize("owner", ["series", "frame"])
@pytest.mark.parametrize(("method", "arg", "stored", "override", "expected"), _REAL_PARAMETERS)
@pytest.mark.parametrize("wrapper", ["array", "scalar"])
def test_real_parameter_reads_numpy_value_before_float_conversion(owner, method, arg, stored, override, expected, wrapper):
    class OverriddenArrayFloat(np.ndarray):
        def __float__(self):
            return override

    class OverriddenScalarFloat(np.float32):
        def __float__(self):
            return override

    # On [0, 8], q=1/4 yields 2 and each stored EWM decay gives alpha=1/2.
    df = volas.DataFrame({"x": [0.0, 8.0]})
    obj = df["x"] if owner == "series" else df
    value = np.array(stored).view(OverriddenArrayFloat) if wrapper == "array" else OverriddenScalarFloat(stored)
    assert float(value) == override
    result = _call_real_parameter(obj, method, arg, value)
    if method == "quantile":
        actual = result if owner == "series" else result["x"]
    else:
        values = (result if owner == "series" else result["x"]).to_list()
        actual = values[0] if arg == "lower" else values[-1]
    assert actual == expected


@pytest.mark.parametrize("owner", ["series", "frame"])
@pytest.mark.parametrize(("arg", "flag"), [("lower", True), ("upper", False)])
@pytest.mark.parametrize("wrap", [np.array, _object_scalar])
def test_clip_retains_the_boolean_identity_of_zero_dimensional_bounds(owner, arg, flag, wrap):
    df = volas.DataFrame({"x": [False, True]})
    obj = df["x"] if owner == "series" else df
    clipped = obj.clip(**{arg: wrap(flag)})
    result = clipped if owner == "series" else clipped["x"]
    assert result.dtype == "bool"
    assert result.to_list() == [flag, flag]


def test_real_magnitude_parameters_keep_their_numeric_protocols():
    class Bound:
        def __index__(self):
            return 1

        def __float__(self):
            return 0.25

    s = volas.DataFrame({"x": [0, 8]})["x"]
    assert s.quantile(Bound()) == 2.0
    assert s.clip(lower=Bound()).to_list() == [1, 8]


@pytest.mark.parametrize("method", ["quantile", "clip"])
def test_real_parameter_propagates_a_numeric_protocol_error(method):
    class Unavailable:
        def __float__(self):
            raise RuntimeError("numeric value unavailable")

    s = volas.DataFrame({"x": [0, 8]})["x"]
    arg = "q" if method == "quantile" else "lower"
    with pytest.raises(RuntimeError) as failure:
        _call_real_parameter(s, method, arg, Unavailable())
    assert str(failure.value) == "numeric value unavailable"
    assert failure.value.__notes__ == [f"while processing '{arg}'"]


def test_clip_keeps_the_explicit_conversion_requirement_for_decimal_bounds():
    s = volas.DataFrame({"x": [0.0, 8.0]})["x"]
    assert s.quantile(float(Decimal("0.25"))) == 2.0
    with pytest.raises(TypeError, match="Decimal has no exact volas dtype"):
        s.clip(lower=Decimal("0.25"))


def test_clip_refuses_an_inexact_unsigned_bound_past_int64():
    # The first odd integer above int64 fits uint64 but rounds down in float64.
    s = volas.DataFrame({"x": [0.0]})["x"]
    with pytest.raises(ValueError, match="9223372036854775809 is not exactly representable as float64"):
        s.clip(lower=np.uint64(2**63 + 1))


def test_timezone_conversion_propagates_utcoffset_error():
    class BrokenZone(tzinfo):
        def utcoffset(self, dt):
            raise RuntimeError("offset unavailable")

    with pytest.raises(RuntimeError, match="offset unavailable"):
        volas.Timestamp(0, tz=BrokenZone())


def test_unsigned_numpy_timestamp_overflow_keeps_its_error_type():
    with pytest.raises(OverflowError):
        volas.Timestamp(np.uint64(2**63))


@pytest.mark.parametrize("value", [np.array([5]), np.ma.array([5], mask=[True])])
def test_fillna_rejects_non_scalar_arrays_without_warning(value):
    col = volas.DataFrame({"x": [1, None]})["x"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError):
            col.fillna(value)


@pytest.mark.parametrize("entry", ["series", "frame", "constructor"])
@pytest.mark.parametrize(
    ("value", "error"),
    [(1.25, volas.errors.PrecisionLossError), (np.float32(-1.25), volas.errors.PrecisionLossError),
     (1e20, OverflowError), (3_000_000_000, OverflowError)],
)
def test_int32_cast_reports_the_loss_kind(entry, value, error):
    data = {"x": np.array([value])}
    with pytest.raises(error):
        if entry == "constructor":
            volas.DataFrame(data, dtype="int32")
        else:
            df = volas.DataFrame(data)
            obj = df["x"] if entry == "series" else df
            obj.astype("int32" if entry == "series" else {"x": "int32"})


@pytest.mark.parametrize("where", ["max_version", "dl_device"])
@pytest.mark.parametrize("invalid", [True, np.bool_(True), np.ma.array(1, mask=True)])
def test_dlpack_integer_pairs_reject_bool_and_masked_parts(where, invalid):
    s = volas.DataFrame({"x": [1.0]})["x"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError):
            s.__dlpack__(**{where: (invalid, 0)})


@pytest.mark.parametrize("entry", ["constructor", "index", "setitem", "series-isin", "frame-isin", "datetime"])
def test_sequence_length_overflow_propagates(entry):
    values = range(2**64)
    frame = volas.DataFrame({"x": [1]})
    actions = {
        "constructor": lambda: volas.DataFrame({"x": values}),
        "index": lambda: volas.DataFrame({"x": [1]}, index=values),
        "setitem": lambda: frame.__setitem__("y", values),
        "series-isin": lambda: frame["x"].isin(values),
        "frame-isin": lambda: frame.isin(values),
        "datetime": lambda: volas.to_datetime(values),
    }
    with pytest.raises(OverflowError):
        actions[entry]()


def test_big_integer_does_not_combine_bitwise_with_a_bool_series():
    col = volas.DataFrame({"x": [True, False]})["x"]
    with pytest.raises(TypeError, match="astype"):
        col & (1 << 1024)


def test_fill_reports_overflow_from_float_conversion():
    col = volas.DataFrame({"x": [1.0, None]})["x"]
    with pytest.raises(OverflowError):
        col.fillna(1 << 1024)


@pytest.mark.parametrize("owner", ["series", "frame"])
def test_equals_with_an_unrelated_object_returns_false(owner):
    df = volas.DataFrame({"x": [1]})
    left, right = (df, df["x"]) if owner == "frame" else (df["x"], df)
    assert left.equals(right) is False
    assert left.equals(None) is False


@pytest.mark.parametrize(
    ("owner", "methods", "arg", "expected"),
    [
        ("frame", "all any count idxmax idxmin kurt max mean median min nunique prod quantile sem skew std sum var", "axis", 0),
        ("series", "all any max mean min prod std sum var", "axis", None),
        ("frame", "round", "decimals", 0),
        ("series", "round", "decimals", 0),
        ("frame", "to_string", "na_rep", "<NA>"),
        ("series", "to_string", "na_rep", "<NA>"),
    ],
)
def test_method_signature_defaults_can_be_forwarded(owner, methods, arg, expected):
    df = volas.DataFrame({"x": [1.25, 3.75]})
    obj = df["x"] if owner == "series" else df
    for name in methods.split():
        method = getattr(obj, name)
        sig = inspect.signature(method)
        assert sig.parameters[arg].default is expected or sig.parameters[arg].default == expected, name
        bound = sig.bind()
        bound.apply_defaults()
        method(*bound.args, **bound.kwargs)


def test_read_csv_default_header_can_be_forwarded(tmp_path):
    sig = inspect.signature(volas.read_csv)
    assert sig.parameters["header"].default is True
    path = tmp_path / "one.csv"
    path.write_text("x\n1\n")
    bound = sig.bind(path)
    bound.apply_defaults()
    assert volas.read_csv(*bound.args, **bound.kwargs)["x"].to_list() == [1]


def test_migration_guide_uses_string_export_dtypes():
    migration = (Path(__file__).resolve().parents[1] / "docs/migration-3-to-4.md").read_text()
    assert "or `dtype='float64'` / `'object'`" in migration
    col = volas.DataFrame({"x": [True, None]})["x"]
    assert col.to_numpy(dtype="float64")[0] == 1.0
    assert col.to_numpy(dtype="object")[0] is True


def test_migration_guide_explains_the_integer_error_message():
    migration = (Path(__file__).resolve().parents[1] / "docs/migration-3-to-4.md").read_text()
    with pytest.raises(TypeError, match="argument must be an integer") as err:
        volas.DataFrame({"x": [1]}).head("bad")
    assert "while processing 'n'" in err.value.__notes__
    assert "`argument must be an integer`" in migration
    assert "the exception type and the reason are unchanged" not in migration


@pytest.mark.parametrize("target", ["projection", "loc-columns", "csv-missing-markers"])
def test_sequence_length_overflow_propagates_during_parameter_probing(target, tmp_path):
    path = tmp_path / "one.csv"
    path.write_text("x\n1\n")
    values = range(2**64)
    df = volas.DataFrame({"x": [1]})
    with pytest.raises(OverflowError):
        if target == "projection":
            df[values]
        elif target == "loc-columns":
            df.loc[:, values]
        else:
            volas.read_csv(path, na_values=values)


@pytest.mark.parametrize("operation", ["arithmetic", "comparison"])
def test_large_integer_overflow_keeps_its_type_in_numeric_operators(operation):
    col = volas.DataFrame({"x": [1.0]})["x"]
    with pytest.raises(OverflowError):
        if operation == "arithmetic":
            col + (1 << 1024)
        else:
            col == (1 << 1024)


def test_float_int32_cast_still_rejects_non_finite_values():
    for value in (float("inf"), float("-inf")):
        with pytest.raises(OverflowError, match="out of the int32 range"):
            volas.DataFrame({"x": [value]})["x"].astype("int32")
    with pytest.raises(ValueError, match="NaN is not exactly representable as int32"):
        volas.DataFrame({"x": [float("nan")]})["x"].astype("int32")


@pytest.mark.parametrize("dtype", ["i1", ">i2"])
def test_narrow_integer_array_respects_strides_and_byte_order(dtype):
    values = np.array([7, -3], dtype=dtype)[::-1]
    col = volas.DataFrame({"x": values})["x"]
    assert col.dtype == "int64"
    assert col.to_list() == [-3, 7]


def test_numpy_string_dtype_reads_its_missing_sentinel():
    values = np.array([None, "A"], dtype=np.dtypes.StringDType(na_object=None))
    assert volas.DataFrame({"x": values})["x"].to_list() == [volas.NA, "A"]


def test_masked_numpy_binary_array_has_no_column():
    values = np.ma.array(np.array([b"1234"], dtype=np.dtype((np.void, 4))), mask=[True])
    with pytest.raises(TypeError) as refused:
        volas.DataFrame({"x": values})
    assert re.fullmatch(BYTES_REFUSAL, str(refused.value))


@pytest.mark.parametrize("operation", ["arithmetic", "comparison"])
def test_integer_protocol_result_keeps_its_overflow_type(operation):
    class LargeIndex:
        def __index__(self):
            return 1 << 1024

    col = volas.DataFrame({"x": [1.0]})["x"]
    with pytest.raises(OverflowError):
        if operation == "arithmetic":
            col + LargeIndex()
        else:
            col == LargeIndex()


@pytest.mark.parametrize("operation", ["fill", "logical", "arithmetic", "comparison"])
def test_float_protocol_overflow_is_not_a_type_mismatch(operation):
    class TooLarge:
        def __float__(self):
            raise OverflowError("numeric value is out of range")

    col = volas.DataFrame({"x": [1.0, None]})["x"]
    value = TooLarge()
    if operation == "logical":
        # a float column has no bitwise operation, whatever its operand
        with pytest.raises(TypeError, match="^bitwise operands require boolean or integer dtype$"):
            col & value
        return
    with pytest.raises(OverflowError, match="numeric value is out of range"):
        if operation == "fill":
            col.fillna(value)
        elif operation == "arithmetic":
            col + value
        else:
            col == value


def test_mixed_frame_clip_rejects_boolean_bounds():
    frame = volas.DataFrame({"flag": [True, False], "x": [1.0, 2.0]})
    with pytest.raises(TypeError):
        frame.clip(lower=True)


def test_boolean_frame_clip_keeps_typed_boolean_bounds():
    frame = volas.DataFrame({"flag": [False, True]})
    clipped = frame.clip(lower=True)
    assert clipped["flag"].dtype == "bool"
    assert clipped["flag"].to_list() == [True, True]


@pytest.mark.parametrize("owner", ["series", "frame"])
def test_clip_probes_scalar_bound_shape_once(owner):
    class ScalarBound:
        def __init__(self):
            self.array_calls = 0

        def __array__(self):
            self.array_calls += 1
            return np.array(2.0)

        def __float__(self):
            return 2.0

    frame = volas.DataFrame({"x": [1.0, 3.0]})
    bound = ScalarBound()
    obj = frame["x"] if owner == "series" else frame
    clipped = obj.clip(lower=bound)
    assert (clipped if owner == "series" else clipped["x"]).to_list() == [2.0, 3.0]
    assert bound.array_calls == 1


@pytest.mark.parametrize("kind", ["rolling", "expanding"])
def test_window_quantile_accepts_a_real_probability(kind):
    frame = volas.DataFrame({"x": [1.0, 3.0]})
    if kind == "rolling":
        assert frame.rolling(2).quantile(np.float32(0.5))["x"].to_list()[-1] == 2.0
    else:
        assert frame.expanding().quantile(np.float32(0.5))["x"].to_list() == [1.0, 2.0]
        assert frame["x"].expanding().quantile(np.float32(0.5)).to_list() == [1.0, 2.0]


def test_custom_numeric_protocols_preserve_their_values():
    class Count:
        def __index__(self):
            return 2

    class Rate:
        def __float__(self):
            return 0.5

    col = volas.DataFrame({"x": [1]})["x"]
    assert (col + Count()).to_list() == [3]
    assert (col + Rate()).to_list() == [1.5]
    with pytest.raises(TypeError, match="unsupported operand"):
        col + object()


def test_timezone_object_can_use_a_fixed_offset_without_a_string_key():
    from datetime import timedelta

    class FixedZone(tzinfo):
        key = 7

        def utcoffset(self, dt):
            return timedelta(minutes=90)

    assert volas.Timestamp(0, tz=FixedZone()) == volas.Timestamp(0, tz="+01:30")


def test_column_selection_accepts_a_sequence_of_names():
    frame = volas.DataFrame({"x": [1], "y": [2]})
    assert frame[["y", "x"]].columns == ["y", "x"]
