"""First-principles exception taxonomy tests.

Every domain failure raises a subclass of both ``volas.VolasError`` and the
matching Python built-in exception (``TypeError``, ``OverflowError``, or
``ValueError``). Each test asserts both the specific ``volas.errors`` subclass
and the Python built-in class.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

import volas
from volas import DataFrame, Series, errors, to_datetime


def _assert_exception_classes(exc: BaseException, volas_cls: type[Exception], builtin_cls: type[Exception]) -> None:
    assert isinstance(exc, volas_cls), f"expected {volas_cls.__name__}, got {type(exc).__name__}: {exc}"
    assert isinstance(exc, builtin_cls), f"expected {builtin_cls.__name__}, got {type(exc).__name__}: {exc}"
    assert isinstance(exc, errors.VolasError), f"expected VolasError, got {type(exc).__name__}: {exc}"


def test_volas_errors_hierarchy_and_exports():
    assert issubclass(errors.VolasError, Exception)
    assert issubclass(errors.DTypeError, TypeError)
    assert issubclass(errors.DTypeError, errors.VolasError)
    assert issubclass(errors.UnsupportedDTypeError, errors.DTypeError)
    assert issubclass(errors.UnsupportedDTypeError, TypeError)
    assert issubclass(errors.UnsupportedDTypeError, errors.VolasError)
    assert issubclass(errors.OutOfBoundsError, OverflowError)
    assert issubclass(errors.OutOfBoundsError, ArithmeticError)
    assert issubclass(errors.OutOfBoundsError, errors.VolasError)
    assert issubclass(errors.PrecisionLossError, ValueError)
    assert issubclass(errors.PrecisionLossError, errors.VolasError)
    assert issubclass(errors.InvalidCastValueError, ValueError)
    assert issubclass(errors.InvalidCastValueError, errors.VolasError)
    assert issubclass(errors.DirectiveError, ValueError)
    assert issubclass(errors.DirectiveError, errors.VolasError)
    assert issubclass(errors.DirectiveSyntaxError, errors.DirectiveError)
    assert issubclass(errors.DirectiveSyntaxError, ValueError)
    assert issubclass(errors.DirectiveSyntaxError, errors.VolasError)
    assert issubclass(errors.DirectiveValueError, errors.DirectiveError)
    assert issubclass(errors.DirectiveValueError, ValueError)
    assert issubclass(errors.DirectiveValueError, errors.VolasError)

    for name in (
        "VolasError",
        "DTypeError",
        "UnsupportedDTypeError",
        "OutOfBoundsError",
        "PrecisionLossError",
        "InvalidCastValueError",
        "DirectiveError",
        "DirectiveSyntaxError",
        "DirectiveValueError",
    ):
        assert getattr(volas, name) is getattr(errors, name)


def test_u1_string_column_export_raises_dtype_error():
    frame = DataFrame({"a": [1.0, 2.0], "s": ["1.0", "2.0"]})
    for target in ("float64", "int64", "bool", "datetime64[ns]"):
        with pytest.raises(errors.DTypeError) as ei:
            frame.to_numpy(dtype=target)
        _assert_exception_classes(ei.value, errors.DTypeError, TypeError)

    out = np.full((2, 2), -1.0, dtype=np.float64)
    with pytest.raises(errors.DTypeError) as ei:
        frame.fill_into(out)
    _assert_exception_classes(ei.value, errors.DTypeError, TypeError)
    np.testing.assert_array_equal(out, -1.0)


def test_u3_precision_loss_beyond_2_53_raises_precision_loss_error_not_overflow():
    big = 2**53 + 1
    df = DataFrame({"x": [big]})
    for op in (
        lambda: df.to_numpy(dtype="float64"),
        lambda: df["x"].to_numpy(dtype="float64"),
        lambda: df["x"].astype("float64"),
        lambda: df.fill_into(np.empty((1, 1), dtype=np.float64)),
    ):
        with pytest.raises(errors.PrecisionLossError) as ei:
            op()
        _assert_exception_classes(ei.value, errors.PrecisionLossError, ValueError)
        assert not isinstance(ei.value, OverflowError)

    dt_df = DataFrame({"when": to_datetime([big], unit="ns")})
    with pytest.raises(errors.PrecisionLossError) as ei:
        dt_df.to_numpy(dtype="float64")
    _assert_exception_classes(ei.value, errors.PrecisionLossError, ValueError)

    # True floating magnitude overflow still raises OutOfBoundsError (OverflowError).
    with pytest.raises(errors.OutOfBoundsError) as ei:
        DataFrame({"x": [1e300]})["x"].astype("float32")
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)

    with pytest.raises(errors.OutOfBoundsError) as ei:
        DataFrame({"x": [1.0, None]})["x"].to_numpy(dtype="float16", na_value=1e5)
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)


def test_u4_from_arrow_unsupported_type_raises_unsupported_dtype_error():
    dur = pa.array([1, 2], type=pa.duration("s"))
    with pytest.raises(errors.UnsupportedDTypeError) as ei:
        Series.from_arrow(dur)
    _assert_exception_classes(ei.value, errors.UnsupportedDTypeError, TypeError)
    assert isinstance(ei.value, errors.DTypeError)

    table = pa.table({"d": dur})
    with pytest.raises(errors.UnsupportedDTypeError) as ei:
        DataFrame.from_arrow(table)
    _assert_exception_classes(ei.value, errors.UnsupportedDTypeError, TypeError)


def test_u5_arrow_timestamp_overflow_and_nat_sentinel_raise_out_of_bounds_error():
    coarse_overflow = pa.array([10**12], type=pa.timestamp("s"))
    with pytest.raises(errors.OutOfBoundsError) as ei:
        Series.from_arrow(coarse_overflow)
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)

    sentinel_collision = pa.array([-(2**63)], type=pa.timestamp("ns"))
    with pytest.raises(errors.OutOfBoundsError) as ei:
        Series.from_arrow(sentinel_collision)
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)


@pytest.mark.parametrize("target", ["int64", "int32"])
@pytest.mark.parametrize("inf_value", [float("inf"), float("-inf")])
def test_u6_infinity_to_int_raises_out_of_bounds_error(target, inf_value):
    s = DataFrame({"x": [1.0, inf_value]})["x"]
    with pytest.raises(errors.OutOfBoundsError) as ei:
        s.astype(target)
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)

    with pytest.raises(errors.OutOfBoundsError) as ei:
        s.to_numpy(dtype=target)
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)


@pytest.mark.parametrize("target", ["int64", "int32"])
def test_u6_present_nan_to_int_raises_invalid_cast_value_error(target):
    s = DataFrame({"x": [1.0, float("nan")]})["x"]
    with pytest.raises(errors.InvalidCastValueError) as ei:
        s.astype(target)
    _assert_exception_classes(ei.value, errors.InvalidCastValueError, ValueError)
    assert not isinstance(ei.value, (TypeError, OverflowError))

    with pytest.raises(errors.InvalidCastValueError) as ei:
        s.to_numpy(dtype=target)
    _assert_exception_classes(ei.value, errors.InvalidCastValueError, ValueError)
    assert not isinstance(ei.value, (TypeError, OverflowError))


@pytest.mark.parametrize("bad_na", ["x", "1.5"])
def test_u10_float_target_rejects_any_str_na_value_with_dtype_error(bad_na):
    holes = DataFrame({"x": [1.0, None]})
    with pytest.raises(errors.DTypeError) as ei:
        holes.to_numpy(dtype="float64", na_value=bad_na)
    _assert_exception_classes(ei.value, errors.DTypeError, TypeError)

    out = np.empty((2, 1), dtype=np.float64)
    with pytest.raises(errors.DTypeError) as ei:
        holes.fill_into(out, na_value=bad_na)
    _assert_exception_classes(ei.value, errors.DTypeError, TypeError)


def test_fractional_float_to_int_raises_precision_loss_error():
    value = 1.5
    s = DataFrame({"x": [value]})["x"]
    with pytest.raises(errors.PrecisionLossError) as ei:
        s.to_numpy(dtype="int64")
    _assert_exception_classes(ei.value, errors.PrecisionLossError, ValueError)
    assert not isinstance(ei.value, OverflowError)

    with pytest.raises(errors.PrecisionLossError) as ei:
        s.astype("int32")
    _assert_exception_classes(ei.value, errors.PrecisionLossError, ValueError)

    ints = DataFrame({"x": [1]})["x"]
    with pytest.raises(errors.PrecisionLossError) as ei:
        ints[0] = value
    _assert_exception_classes(ei.value, errors.PrecisionLossError, ValueError)


def test_directive_errors_join_volas_error_hierarchy():
    df = DataFrame({"close": [1.0, 2.0, 3.0]})
    with pytest.raises(errors.DirectiveSyntaxError) as ei:
        df["close >"]
    _assert_exception_classes(ei.value, errors.DirectiveSyntaxError, ValueError)
    assert isinstance(ei.value, errors.DirectiveError)

    with pytest.raises(errors.DirectiveValueError) as ei:
        df["no_such_command:5"]
    _assert_exception_classes(ei.value, errors.DirectiveValueError, ValueError)
    assert isinstance(ei.value, errors.DirectiveError)


def test_float32_fill_wide_integer_distinguishes_precision_loss_from_overflow():
    frame = DataFrame({"x": np.ma.array([np.nan], dtype=np.float32, mask=[True])})
    inexact = (1 << 63) + (1 << 39)
    with pytest.raises(errors.PrecisionLossError) as ei:
        frame["x"].fillna(inexact)
    _assert_exception_classes(ei.value, errors.PrecisionLossError, ValueError)
    assert not isinstance(ei.value, (TypeError, OverflowError))

    with pytest.raises(errors.OutOfBoundsError) as ei:
        frame["x"].fillna(2**128)
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)


@pytest.mark.parametrize("spec", ["object", "O", "complex128", "datetime64[weeks]", "unknown_dtype"])
def test_unrecognized_dtype_specifier_raises_unsupported_dtype_error(spec):
    with pytest.raises(errors.UnsupportedDTypeError) as ei:
        DataFrame({"x": [1, 2]}).astype({"x": spec})
    _assert_exception_classes(ei.value, errors.UnsupportedDTypeError, TypeError)
    assert isinstance(ei.value, errors.DTypeError)

    with pytest.raises(errors.UnsupportedDTypeError) as ei:
        DataFrame({"x": [1, 2]}, dtype=spec)
    _assert_exception_classes(ei.value, errors.UnsupportedDTypeError, TypeError)
    assert isinstance(ei.value, errors.DTypeError)


def test_declared_dtype_mismatch_raises_dtype_error():
    class Declared:
        def __init__(self, cells, dtype):
            self.cells = list(cells)
            self.dtype = np.dtype(dtype)
            self.shape = (len(self.cells),)
            self.ndim = 1

        def __len__(self):
            return len(self.cells)

        def __getitem__(self, i):
            return self.cells[i]

        def tolist(self):
            return list(self.cells)

    with pytest.raises(errors.DTypeError, match=r'column "a": declared float64 values cannot hold text') as ei:
        DataFrame({"a": Declared(["x"], "f8")})
    _assert_exception_classes(ei.value, errors.DTypeError, TypeError)

    df = DataFrame({"ok": [1.0]})
    with pytest.raises(errors.DTypeError, match=r'column "bad": declared float64 values cannot hold text') as ei:
        df["bad"] = Declared(["x"], "f8")
    _assert_exception_classes(ei.value, errors.DTypeError, TypeError)


def test_bytes_scalar_broadcast_raises_unsupported_dtype_error():
    df = DataFrame({"a": [1, 2]})
    with pytest.raises(errors.UnsupportedDTypeError, match="bytes have no volas dtype") as ei:
        df["b"] = b"abc"
    _assert_exception_classes(ei.value, errors.UnsupportedDTypeError, TypeError)
    assert isinstance(ei.value, errors.DTypeError)


def test_wide_integer_and_complex64_fill_distinguish_overflow_from_precision_loss():
    s = DataFrame({"x": np.array([1.0], dtype=np.float32)})["x"]
    with pytest.raises(errors.OutOfBoundsError) as ei:
        s[0] = 2**128
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)

    with pytest.raises(errors.PrecisionLossError) as ei:
        s[0] = (1 << 63) + (1 << 39)
    _assert_exception_classes(ei.value, errors.PrecisionLossError, ValueError)
    assert not isinstance(ei.value, OverflowError)

    holes = DataFrame({"x": [1.0, None]})
    for overflow_fill in (complex(1e300, 0.0), complex(0.0, 1e300)):
        with pytest.raises(errors.OutOfBoundsError, match="out of the float32 range") as ei:
            holes.to_numpy(dtype="complex64", na_value=overflow_fill)
        _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)

    rounded = complex(1.25, 1.0 + 2**-40)
    np.testing.assert_array_equal(
        holes.to_numpy(dtype="complex64", na_value=rounded),
        np.array([[1.0], [rounded]], dtype=np.complex64),
    )

    with pytest.raises(errors.PrecisionLossError, match="not exactly representable as float32") as ei:
        holes.to_numpy(dtype="complex64", na_value=2**24 + 1)
    _assert_exception_classes(ei.value, errors.PrecisionLossError, ValueError)
    assert not isinstance(ei.value, OverflowError)


def test_all_pyerr_constructions_go_through_errors_rs():
    import pathlib
    import re

    src_root = pathlib.Path(__file__).resolve().parent.parent / "crates" / "volas-python" / "src"
    pattern = re.compile(r"\b(Py[A-Za-z]*Error::new_err|PyErr::new|PyErr::from_type)\b")
    offenders: list[str] = []
    for path in sorted(src_root.rglob("*.rs")):
        if path.name == "errors.rs":
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if pattern.search(line):
                offenders.append(f"{path.relative_to(src_root)}:{lineno}: {line.strip()}")
    assert offenders == [], "Ad-hoc PyErr constructions found outside errors.rs:\n" + "\n".join(offenders)


def test_integer_target_na_value_errors_use_volas_error_hierarchy():
    holes = DataFrame({"x": [1, None]})
    with pytest.raises(errors.InvalidCastValueError) as ei:
        holes.to_numpy(dtype="int64", na_value=float("nan"))
    _assert_exception_classes(ei.value, errors.InvalidCastValueError, ValueError)

    for dtype, bad_fill in (
        ("int64", float("inf")),
        ("int64", float("-inf")),
        ("int64", 2**100),
        ("int32", 2**32),
        ("uint8", -1),
    ):
        with pytest.raises(errors.OutOfBoundsError) as ei:
            holes.to_numpy(dtype=dtype, na_value=bad_fill)
        _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)

    with pytest.raises(errors.PrecisionLossError) as ei:
        holes.to_numpy(dtype="int64", na_value=1.5)
    _assert_exception_classes(ei.value, errors.PrecisionLossError, ValueError)

    got = holes.to_numpy(dtype="int64", na_value=-0.0)
    np.testing.assert_array_equal(got.ravel(), np.array([1, 0], dtype=np.int64))


def test_lead_history_precision_loss_preserves_precision_loss_error():
    big = (1 << 53) + 1
    df = DataFrame({"close": np.array([big, 1, 2, 3, 4], dtype=np.int64)}, window=3, max_lookback=2)
    with pytest.raises(errors.PrecisionLossError) as ei:
        df["close"] = [1.5, 2.5, 3.5]
    _assert_exception_classes(ei.value, errors.PrecisionLossError, ValueError)
    assert not isinstance(ei.value, TypeError)


def test_static_dtype_rejections_and_arrow_decimal_overflow_use_volas_errors():
    from decimal import Decimal

    floats = DataFrame({"x": [1.0, 2.0]})["x"]
    with pytest.raises(errors.DTypeError) as ei:
        floats.value_counts()
    _assert_exception_classes(ei.value, errors.DTypeError, TypeError)

    ints = DataFrame({"x": [1, 2]})["x"]
    for op in (
        lambda: ints.where(ints > 1, "bad"),
        lambda: DataFrame({"x": [1, None]})["x"].fillna("bad"),
        lambda: DataFrame({"s": ["a", None]})["s"].fillna(1),
        lambda: DataFrame({"b": [True, None]})["b"].fillna(2),
        lambda: ints & 1.5,
        lambda: DataFrame({"x": [1, 2]}).where(DataFrame({"x": [1, 2]}), 0),
        lambda: DataFrame({"x": [1.0]}).fill_into(np.empty((1, 1), dtype=np.int64)),
    ):
        with pytest.raises(errors.DTypeError) as ei:
            op()
        _assert_exception_classes(ei.value, errors.DTypeError, TypeError)

    with pytest.raises(errors.OutOfBoundsError) as ei:
        _ = ints & (1 << 80)
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)

    with pytest.raises(errors.UnsupportedDTypeError) as ei:
        DataFrame({"x": [Decimal("1.5")]})
    _assert_exception_classes(ei.value, errors.UnsupportedDTypeError, TypeError)


def test_directive_execution_nan_policy_raise_is_value_error_not_directive_error():
    df = DataFrame({"close": [1.0, float("nan"), 3.0]})
    with pytest.raises(ValueError) as ei:
        df.exec("ma:2", nan_policy="raise")
    assert not isinstance(ei.value, errors.DirectiveError)


def test_append_dict_int_label_overflow_and_bitwise_overflow_use_volas_errors():
    df = DataFrame({"k": [1, 2], "v": [10, 20]}).set_index("k")
    with pytest.raises(errors.OutOfBoundsError, match="out of the int64 range") as ei:
        df.append({"k": 2**70, "v": 30})
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)

    s32 = DataFrame({"x": np.array([1, 2], dtype=np.int32)})["x"]
    with pytest.raises(errors.OutOfBoundsError, match="out of the int32 range") as ei:
        _ = s32 & (1 << 40)
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)

    s64 = DataFrame({"x": [1, 2]})["x"]
    with pytest.raises(errors.OutOfBoundsError, match="out of the int64 range") as ei:
        _ = s64 & (1 << 130)
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)


def test_extract_integer_arguments_overflow_use_volas_out_of_bounds_error():
    df = DataFrame({"x": [1.0, 2.0, 3.0]})
    with pytest.raises(errors.OutOfBoundsError, match="out of the int64 range") as ei:
        df.head(2**70)
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)

    with pytest.raises(errors.OutOfBoundsError, match="out of the int64 range") as ei:
        df.tail(2**70)
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)

    with pytest.raises(errors.OutOfBoundsError, match=r"^window is too large$") as ei:
        df["x"].rolling(2**70)
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)

    with pytest.raises(errors.OutOfBoundsError, match="out of the int64 range") as ei:
        df["x"].shift(2**70)
    _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)

    for huge in (2**100, 2**130):
        with pytest.raises(errors.OutOfBoundsError, match=r"^window is too large$") as ei:
            DataFrame({"x": [1.0]}, window=huge, max_lookback=0)
        _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)
        assert "int128" not in str(ei.value)

    for huge in (2**100, 2**130):
        with pytest.raises(errors.OutOfBoundsError, match=r"^max_lookback is too large$") as ei:
            DataFrame({"x": [1.0]}, window=10, max_lookback=huge)
        _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)
        assert "int128" not in str(ei.value)

    ts = volas.Timestamp(0)
    for op in (lambda: ts + (1 << 70), lambda: ts - (1 << 70)):
        with pytest.raises(errors.OutOfBoundsError, match="out of the int64 range") as ei:
            op()
        _assert_exception_classes(ei.value, errors.OutOfBoundsError, OverflowError)


def test_no_unmapped_bare_integer_extract_in_volas_python():
    import pathlib
    import re

    src_root = pathlib.Path(__file__).resolve().parent.parent / "crates" / "volas-python" / "src"
    pattern = re.compile(
        r"(?:extract::<[iu](?:8|16|32|64|128|size)>\(\)\?|integer_argument\([^)]*\)\?\.extract(?:::<[^>]*>)?\(\))"
    )
    direct_bind_re = re.compile(r"\blet\s+(?:Some\()?(\w+)\)?\s*=\s*[^;]*(?:index_integer|integer_argument)\(")
    match_arm_re = re.compile(r"\bSome\((\w+)\)\s*=>")
    allowlist = {
        ("arrow.rs", 'let chunks = obj.getattr("num_chunks")?.extract::<usize>()?;'),
        ("arrow.rs", 'let has_nulls = chunk.getattr("null_count")?.extract::<usize>()? != 0;'),
        ("cell_scalar.rs", "Some(DType::I32) => Ok(Some(Column::i32(vec![item.extract::<i32>()?]))),"),
        ("cell_scalar.rs", "Some(DType::I64) => Ok(Some(Column::i64(vec![item.extract::<i64>()?]))),"),
        ("cell_scalar.rs", "Ok(bytes.extract::<usize>()? as u128)"),
        ("coerce.rs", 'let raw = obj.call_method1("astype", ("int64",))?.call_method0("item")?.extract::<i64>()?;'),
        ("pyheap.rs", 'let basic = ty.getattr("__basicsize__")?.extract::<u128>()?;'),
        ("pyheap.rs", 'let gc = if ty.getattr("__flags__")?.extract::<u64>()? & HAVE_GC != 0 { layout.sizes.gc_header } else { 0 };'),
    }
    offenders: list[str] = []
    for path in sorted(src_root.rglob("*.rs")):
        rel = str(path.relative_to(src_root))
        lines = path.read_text(encoding="utf-8").splitlines()
        active_vars: dict[str, int] = {}
        pending_match_until = 0
        for lineno, line in enumerate(lines, start=1):
            stripped = line.strip()
            if pattern.search(stripped) and (rel, stripped) not in allowlist:
                offenders.append(f"{rel}:{lineno}: {stripped}")
            if rel == "convert.rs":
                continue
            if "index_integer(" in stripped or "integer_argument(" in stripped:
                match = direct_bind_re.search(stripped)
                if match:
                    active_vars[match.group(1)] = lineno + 8
                elif stripped.startswith("match "):
                    pending_match_until = lineno + 3
            if lineno <= pending_match_until:
                arm = match_arm_re.search(stripped)
                if arm:
                    active_vars[arm.group(1)] = lineno + 4
            expired = [name for name, until in active_vars.items() if lineno > until]
            for name in expired:
                del active_vars[name]
            for name in active_vars:
                if (
                    re.search(rf"\b{name}\.extract(?:::<[^>]*>)?\(\)", stripped)
                    and not re.search(rf"\b(?:if\s+let\s+Ok\([^)]*\)\s*=|match)\s+{name}\.extract", stripped)
                    and "applies(" not in stripped
                    and ".unwrap_or" not in stripped
                    and ".map_err" not in stripped
                ):
                    offenders.append(f"{rel}:{lineno}: {stripped}")
    assert offenders == [], "Unmapped bare integer extract()? found in volas-python:\n" + "\n".join(offenders)
