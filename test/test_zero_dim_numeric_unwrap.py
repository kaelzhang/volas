"""Purpose-built regressions for unwrapping zero-dimensional numeric NumPy arrays.

Every zero-dimensional ndarray (signed int, unsigned int, float, non-native byte
order, MaskedArray, void, and ndarray subclasses overriding `__index__` /
`__float__` / `__getitem__` / `item`) must read its underlying array element
through the NumPy base class across list inference, whole-column broadcast,
fills, replace, arithmetic, comparisons, logical ops, plain column writes,
cached directive writes, and integer-protocol positions/labels, while
non-ndarray numeric objects keep the Python `__index__` / `__float__` protocol.
"""

from __future__ import annotations

import operator

import numpy as np
import pandas as pd
import pytest

from volas import NA, DataFrame, Timestamp, to_datetime


class _DifferentValue(np.ndarray):
    """Subclass whose Python numeric hooks lie about the array's element."""

    def __index__(self):
        return 9

    def __float__(self):
        return 9.0

    def __getitem__(self, key):
        raise AssertionError("subclass __getitem__ must not be called")

    def item(self, *args):
        raise AssertionError("subclass item() must not be called")


class _NanOverride(np.ndarray):
    """Subclass whose __float__ returns NaN while the array holds a finite value."""

    def __index__(self):
        return 9

    def __float__(self):
        return float("nan")

    def __getitem__(self, key):
        raise AssertionError("subclass __getitem__ must not be called")

    def item(self, *args):
        raise AssertionError("subclass item() must not be called")


class _FiniteOverride(np.ndarray):
    """Subclass whose __float__ returns a finite value while the array holds NaN."""

    def __index__(self):
        return 2

    def __float__(self):
        return 2.0

    def __getitem__(self, key):
        raise AssertionError("subclass __getitem__ must not be called")

    def item(self, *args):
        raise AssertionError("subclass item() must not be called")


class _RaisingOverride(np.ndarray):
    """Subclass whose __index__ and __float__ both raise."""

    def __index__(self):
        raise RuntimeError("subclass __index__ must not be called")

    def __float__(self):
        raise RuntimeError("subclass __float__ must not be called")

    def __getitem__(self, key):
        raise AssertionError("subclass __getitem__ must not be called")

    def item(self, *args):
        raise AssertionError("subclass item() must not be called")


SUBCLASSES = [_DifferentValue, _NanOverride, _RaisingOverride]
SUBCLASS_IDS = ["different-value", "nan-override", "raising-override"]


def _make_zero_dim(value, dtype: str, cls: type[np.ndarray]):
    return np.array(value, dtype=dtype).view(cls)


# --- Signed, unsigned, and floating-point 0-d subclasses across all entries ---


@pytest.mark.parametrize("cls", SUBCLASSES, ids=SUBCLASS_IDS)
@pytest.mark.parametrize(
    ("dtype", "raw", "expected_list_dtype", "expected_broadcast_dtype", "expected_val"),
    [
        ("i4", 2, "int64", "int32", 2),
        (">i4", 2, "int64", "int32", 2),
        ("i8", 2, "int64", "int64", 2),
        (">i8", 2, "int64", "int64", 2),
        ("u4", 2, "int64", "int64", 2),
        (">u4", 2, "int64", "int64", 2),
        ("u8", 2, "int64", "int64", 2),
        (">u8", 2, "int64", "int64", 2),
        ("f2", 2.5, "float64", "float64", 2.5),
        ("f4", 2.5, "float64", "float32", 2.5),
        (">f4", 2.5, "float64", "float32", 2.5),
        ("f8", 2.5, "float64", "float64", 2.5),
        (">f8", 2.5, "float64", "float64", 2.5),
    ],
)
def test_zero_dim_numeric_subclass_list_broadcast_and_pandas_interop(
    cls, dtype, raw, expected_list_dtype, expected_broadcast_dtype, expected_val
):
    v = _make_zero_dim(raw, dtype, cls)

    # List inference (dense, with None, with volas.NA)
    dense = DataFrame({"x": [v]})["x"]
    assert dense.dtype == expected_list_dtype
    assert dense.to_list() == [expected_val]

    for seq in ([v, None], [v, NA]):
        with_missing = DataFrame({"x": seq})["x"]
        assert with_missing.dtype == expected_list_dtype
        assert with_missing.isna().to_list() == [False, True]
        if expected_list_dtype == "int64":
            assert with_missing.to_list() == [expected_val, NA]
        else:
            assert with_missing.to_list()[0] == expected_val

    # Whole-column list assignment and broadcast
    df = DataFrame({"x": [0.0, 1.0]})
    df["listed"] = [v, v]
    assert df["listed"].dtype == expected_list_dtype
    assert df["listed"].to_list() == [expected_val, expected_val]

    df["broadcast"] = v
    assert df["broadcast"].dtype == expected_broadcast_dtype
    assert df["broadcast"].to_list() == [expected_val, expected_val]

    # isin on Series and DataFrame
    probe = DataFrame({"x": [expected_val, 9]})
    assert probe["x"].isin([v]).to_list() == [True, False]
    assert probe.isin([v])["x"].to_list() == [True, False]

    # pandas object column and to_datetime list ingestion
    pdf = pd.DataFrame({"x": pd.Series([v], dtype=object)})
    assert DataFrame.from_pandas(pdf)["x"].to_list() == [expected_val]

    if expected_list_dtype == "int64":
        assert DataFrame({"x": [1]}, index=[v]).index.tolist() == [expected_val]
        assert to_datetime([v], unit="s").to_list() == [Timestamp(2_000_000_000, tz="UTC")]


@pytest.mark.parametrize("cls", SUBCLASSES, ids=SUBCLASS_IDS)
@pytest.mark.parametrize(
    ("dtype", "raw", "expected"),
    [
        ("i4", 2, 2),
        (">i8", 2, 2),
        (">u4", 2, 2),
        (">u8", 2, 2),
        (">f4", 2.5, 2.5),
        (">f8", 2.5, 2.5),
    ],
)
def test_zero_dim_numeric_subclass_arithmetic_compare_logic_fill_and_replace(
    cls, dtype, raw, expected
):
    v = _make_zero_dim(raw, dtype, cls)
    is_float = dtype.endswith(("f4", "f8"))
    base_values = [2.5, 3.5] if is_float else [2, 3]
    df = DataFrame({"x": base_values})
    s = df["x"]

    # Arithmetic (direct and reflected) and comparisons
    assert (s + v).to_list() == [base_values[0] + expected, base_values[1] + expected]
    assert (v + s).to_list() == [expected + base_values[0], expected + base_values[1]]
    assert (s == v).to_list() == [True, False]
    assert (df == v)["x"].to_list() == [True, False]
    assert s.between(v, base_values[0]).to_list() == [True, False]

    # Logical op with truthy numeric 0-d subclass
    flags = DataFrame({"b": [True, False]})["b"]
    assert (flags & v).to_list() == [True, False]

    # fillna / where / mask on Series and DataFrame
    with_hole = DataFrame({"x": [base_values[1], None]})
    sh = with_hole["x"]
    assert sh.fillna(v).to_list() == [base_values[1], expected]
    assert sh.where(sh.notna(), v).to_list() == [base_values[1], expected]
    assert sh.mask(sh.isna(), v).to_list() == [base_values[1], expected]
    assert with_hole.fillna(v)["x"].to_list() == [base_values[1], expected]
    assert with_hole.where(with_hole.notna(), v)["x"].to_list() == [base_values[1], expected]
    assert with_hole.mask(with_hole.isna(), v)["x"].to_list() == [base_values[1], expected]

    # replace match and replacement on Series and DataFrame
    target = 10.5 if is_float else 10
    assert s.replace(v, target).to_list() == [target, base_values[1]]
    assert s.replace(base_values[1], v).to_list() == [base_values[0], expected]
    assert df.replace(v, target)["x"].to_list() == [target, base_values[1]]
    assert df.replace(base_values[1], v)["x"].to_list() == [base_values[0], expected]


@pytest.mark.parametrize("cls", SUBCLASSES, ids=SUBCLASS_IDS)
@pytest.mark.parametrize(
    ("dtype", "raw", "expected"),
    [
        (">i4", 2, 2),
        (">u8", 2, 2),
        (">f4", 2.5, 2.5),
        (">f8", 2.5, 2.5),
    ],
)
def test_zero_dim_numeric_subclass_plain_column_writes_and_append(cls, dtype, raw, expected):
    v = _make_zero_dim(raw, dtype, cls)
    is_float = dtype.endswith(("f4", "f8"))
    init = [0.5, 1.5] if is_float else [0, 1]

    for entry in ("iat", "at", "iloc", "loc", "row-mask", "cell-mask", "series-set", "append"):
        df = DataFrame({"x": init})
        s = df["x"]
        match entry:
            case "iat":
                df.iat[0, 0] = v
                assert df["x"].to_list() == [expected, init[1]]
            case "at":
                df.at[0, "x"] = v
                assert df["x"].to_list() == [expected, init[1]]
            case "iloc":
                df.iloc[0, 0] = v
                assert df["x"].to_list() == [expected, init[1]]
            case "loc":
                df.loc[0, "x"] = v
                assert df["x"].to_list() == [expected, init[1]]
            case "row-mask":
                df[[True, False]] = v
                assert df["x"].to_list() == [expected, init[1]]
            case "cell-mask":
                mask = DataFrame({"x": [True, False]})
                df[mask] = v
                assert df["x"].to_list() == [expected, init[1]]
            case "series-set":
                s[0] = v
                assert s.to_list() == [expected, init[1]]
            case "append":
                df.append({"x": v})
                assert df["x"].to_list() == [init[0], init[1], expected]


@pytest.mark.parametrize("cls", SUBCLASSES, ids=SUBCLASS_IDS)
@pytest.mark.parametrize(
    ("dtype", "raw", "expected"),
    [
        (">i4", 2, 2.0),
        (">u4", 2, 2.0),
        (">f4", 2.5, 2.5),
        (">f8", 2.5, 2.5),
    ],
)
def test_zero_dim_numeric_subclass_cached_directive_column_writes(cls, dtype, raw, expected):
    v = _make_zero_dim(raw, dtype, cls)

    # Writing directly into a cached directive column turns it into plain data with the real element
    for entry in ("iat", "at", "iloc", "loc", "row-mask", "cell-mask"):
        df = DataFrame({"close": [10.0, 20.0, 30.0]})
        _ = df["ma:2"]
        match entry:
            case "iat":
                df.iat[1, 1] = v
            case "at":
                df.at[1, "ma:2"] = v
            case "iloc":
                df.iloc[1, 1] = v
            case "loc":
                df.loc[1, "ma:2"] = v
            case "row-mask":
                df[[False, True, False]] = v
            case "cell-mask":
                mask = DataFrame({"close": [False, False, False], "ma:2": [False, True, False]})
                df[mask] = v
        assert df["ma:2"].to_list()[1] == expected

    # Writing a source column invalidates and recomputes the cached directive using the real element
    df = DataFrame({"close": [10.0, 20.0, 30.0]})
    _ = df["ma:2"]
    df.iat[0, 0] = v
    expected_ma = (expected + 20.0) / 2.0
    assert df["ma:2"].to_list()[1] == expected_ma


def test_zero_dim_nan_subclass_reads_underlying_nan_not_finite_override():
    v_nan = _make_zero_dim(np.nan, ">f8", _FiniteOverride)

    assert DataFrame({"x": [v_nan, 1.0]})["x"].isna().to_list() == [True, False]

    df = DataFrame({"x": [1, 2]})
    df.iat[0, 0] = v_nan
    assert df["x"].to_list() == [NA, 2]

    df_f = DataFrame({"x": [1.0, 2.0]})
    df_f["v"] = v_nan
    assert df_f["v"].isna().to_list() == [True, True]

    assert df_f["x"].fillna(v_nan).to_list() == [1.0, 2.0]
    assert (DataFrame({"b": [True, False]})["b"] & v_nan).to_list() == [NA, False]


def test_zero_dim_unsigned_overflow_and_exact_int64_checks_bypass_subclass():
    ovf_exact = _make_zero_dim(2**63, ">u8", _DifferentValue)
    ovf_inexact = _make_zero_dim(2**63 + 1, ">u8", _DifferentValue)
    big_i64 = _make_zero_dim(2**53 + 1, ">i8", _DifferentValue)

    # 2**63 overflows int64 on list inference, broadcast, and int column write
    with pytest.raises(OverflowError):
        DataFrame({"x": [ovf_exact]})
    with pytest.raises(OverflowError):
        DataFrame({"x": [1]}).__setitem__("u", ovf_exact)
    with pytest.raises(OverflowError):
        DataFrame({"x": [1]}).iat.__setitem__((0, 0), ovf_exact)

    # 2**63 is exact in float64, while 2**63 + 1 is rejected as inexact
    df_f = DataFrame({"x": [0.0]})
    df_f.iat[0, 0] = ovf_exact
    assert df_f["x"].to_list() == [float(2**63)]
    assert (DataFrame({"x": [0]})["x"] + ovf_exact).to_list() == [float(2**63)]

    with pytest.raises(TypeError, match="not exactly representable"):
        df_f.iat.__setitem__((0, 0), ovf_inexact)
    with pytest.raises(TypeError, match="not exactly representable"):
        _ = DataFrame({"x": [0]})["x"] + ovf_inexact
    with pytest.raises(TypeError, match="not exactly representable"):
        _ = DataFrame({"x": [0]})["x"] == ovf_inexact
    with pytest.raises(TypeError, match="not exactly representable"):
        DataFrame({"x": [0, None]})["x"].fillna(ovf_inexact)

    # 2**53 + 1 stays exact in int64 and refuses inexact promotion to float64
    assert DataFrame({"x": [big_i64]})["x"].to_list() == [2**53 + 1]
    assert (DataFrame({"x": [2**53, 2**53 + 1]})["x"] == big_i64).to_list() == [False, True]
    with pytest.raises(TypeError):
        DataFrame({"x": [big_i64, 1.5]})
    with pytest.raises(TypeError):
        df_f.iat.__setitem__((0, 0), big_i64)


def test_zero_dim_masked_and_void_subclasses_keep_semantics():
    # Masked 0-d array never reads hidden overflowing value; broadcast preserves dtype + mask
    masked_u64 = np.ma.array(np.uint64(2**63), mask=True)
    assert DataFrame({"x": [1, masked_u64]})["x"].to_list() == [1, NA]
    df = DataFrame({"x": [1, 2]})
    df.iat[0, 0] = masked_u64
    assert df["x"].to_list() == [NA, 2]

    masked_i32 = np.ma.array(np.int32(99), mask=True)
    df["mi32"] = masked_i32
    assert df["mi32"].dtype == "int32"
    assert df["mi32"].to_list() == [NA, NA]

    # Unmasked 0-d MaskedArray reads underlying element and keeps int32 / float32 width
    unmasked_i32 = np.ma.array(np.array(5, dtype=">i4"), mask=False)
    unmasked_f32 = np.ma.array(np.array(1.5, dtype=">f4"), mask=False)
    df["ui32"] = unmasked_i32
    df["uf32"] = unmasked_f32
    assert df["ui32"].dtype == "int32" and df["ui32"].to_list() == [5, 5]
    assert df["uf32"].dtype == "float32" and df["uf32"].to_list() == [1.5, 1.5]
    assert DataFrame({"x": [unmasked_i32]})["x"].to_list() == [5]

    # Void 0-d subclass with fake numeric hooks is rejected everywhere
    fake_void = np.array((1, 2), dtype=[("a", "i4"), ("b", "i4")]).view(_DifferentValue)
    with pytest.raises(TypeError):
        DataFrame({"x": [fake_void]})
    with pytest.raises(TypeError):
        DataFrame({"x": [1]}).iat.__setitem__((0, 0), fake_void)
    with pytest.raises(TypeError):
        _ = DataFrame({"x": [1]})["x"] + fake_void
    with pytest.raises(TypeError):
        DataFrame({"x": [1]}).__setitem__("v", fake_void)


@pytest.mark.parametrize("cls", SUBCLASSES, ids=SUBCLASS_IDS)
def test_zero_dim_integer_subclass_in_positions_counts_and_dict_labels(cls):
    v = _make_zero_dim(1, ">i4", cls)
    df = DataFrame({"id": [0, 2], "x": [10, 20]}).set_index("id")

    assert df.iloc[v]["x"] == 20
    assert df.head(v)["x"].to_list() == [10]
    df.append({"id": v, "x": 30})
    assert df.index.tolist() == [0, 2, 1]
    assert df["x"].to_list() == [10, 20, 30]


def test_non_ndarray_numeric_objects_keep_python_protocol():
    class IntLike:
        def __index__(self):
            return 7

    class FloatLike:
        def __float__(self):
            return 3.5

    class FailingFloat:
        def __float__(self):
            raise RuntimeError("custom float error")

    class FailingIndex:
        def __index__(self):
            raise RuntimeError("custom index error")

    assert DataFrame({"x": [IntLike()]})["x"].to_list() == [7]
    assert DataFrame({"x": [FloatLike()]})["x"].to_list() == [3.5]

    df = DataFrame({"x": [1.0, None]})
    assert (df["x"] + IntLike()).to_list()[0] == 8.0
    assert (df["x"] + FloatLike()).to_list()[0] == 4.5
    assert (df["x"] == IntLike()).to_list() == [False, False]
    assert df["x"].fillna(FloatLike()).to_list() == [1.0, 3.5]
    assert df["x"].replace(1.0, FloatLike()).to_list()[0] == 3.5

    df.iat[0, 0] = IntLike()
    df.append({"x": FloatLike()})
    assert df["x"].to_list()[0] == 7.0
    assert df["x"].to_list()[2] == 3.5

    with pytest.raises(RuntimeError, match="custom float error"):
        _ = df["x"] + FailingFloat()
    with pytest.raises(RuntimeError, match="custom index error"):
        df.iat[0, 0] = FailingIndex()
    with pytest.raises(RuntimeError, match="custom index error"):
        operator.getitem(df.iloc, FailingIndex())
