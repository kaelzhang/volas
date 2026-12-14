"""volas.NA — the native missing-value model (PDEP-16 aligned, no object dtype).

int/bool columns keep their dtype and carry a `volas.NA` in vacated cells
(shift / diff gap), where pandas 3.0 upcasts to float/object. `volas.NA` is a
pure user-facing symbol; storage stays dtype-optimal underneath.
"""

import numpy as np
import pytest

import volas


def _int_na():
    # int64 column with a leading NA from shift: [NA, 1, 2]
    return volas.DataFrame({"a": np.array([1, 2, 3], dtype=np.int64)})["a"].shift(1)


@pytest.mark.parametrize(
    "values, dtype",
    [([11, 22, 33], "int64"), ([1.5, 2.5, 3.5], "float64"), ([True, False, True], "bool"),
     (["2024-01-01", "2024-01-02", "2024-01-03"], "datetime64[ns]")],
)
def test_numpy_masked_array_mask_becomes_na(values, dtype):
    arr = np.ma.array(np.array(values, dtype=dtype), mask=[False, True, False])
    s = volas.DataFrame({"x": arr})["x"]
    assert s.isna().to_list() == [False, True, False]
    assert len(s) == 3 and str(s.dtype) == dtype
    if dtype.startswith("datetime"):
        assert volas.to_datetime(arr).isna().to_list() == [False, True, False]


def test_numpy_masked_array_without_masked_cells_is_dense():
    s = volas.DataFrame({"x": np.ma.array([1, 2], mask=False)})["x"]
    assert s.to_list() == [1, 2]


@pytest.mark.parametrize(
    ("value", "dtype"),
    [
        (np.ma.masked, "float64"),
        (np.ma.array(42.0, mask=True), "float64"),
        (np.ma.array(np.int32(99), mask=True), "int32"),
        (np.ma.array(True, mask=True), "bool"),
        (np.ma.array("secret", mask=True), "str"),
        (np.ma.array(np.datetime64("2024-01-01", "ns"), mask=True), "datetime64[ns]"),
    ],
    ids=["masked-constant", "float", "int32", "bool", "str", "datetime"],
)
def test_masked_numpy_scalar_broadcasts_missing_in_its_dtype(value, dtype):
    for size in (3, 0):
        df = volas.DataFrame({"a": np.arange(size)})
        df["x"] = value
        assert df["x"].isna().to_list() == [True] * size
        assert df.dtypes["x"] == dtype


def test_unmasked_numpy_scalar_broadcasts_its_value_and_dtype():
    df = volas.DataFrame({"a": [1, 2, 3]})
    df["a"] = np.ma.array(np.int32(42), mask=False)
    assert df["a"].to_list() == [42, 42, 42]
    assert df.dtypes["a"] == "int32"


def test_masked_integer_scalar_in_a_list_is_missing_for_construction_and_membership():
    masked = np.ma.array(99, mask=True)
    df = volas.DataFrame({"a": [99, 1]})
    assert volas.DataFrame({"a": [1, masked]})["a"].to_list() == [1, volas.NA]
    assert df["a"].isin([masked, 1]).to_list() == [False, True]
    assert df.isin([masked, 1])["a"].to_list() == [False, True]
    df["a"] = [masked, 1]
    assert df["a"].to_list() == [volas.NA, 1]


@pytest.mark.filterwarnings("error:Warning.*converting a masked element to nan:UserWarning")
def test_masked_scalar_writes_and_fills_use_missing_without_numeric_coercion():
    masked = np.ma.array(99, mask=True)
    df = volas.DataFrame({"a": [1, 2, None]})
    s = df["a"].copy()
    cond = df == 2
    assert df.where(cond, masked)["a"].to_list() == [volas.NA, 2, volas.NA]
    assert df.mask(cond, masked)["a"].to_list() == [1, volas.NA, volas.NA]
    assert s.where(cond["a"], masked).to_list() == [volas.NA, 2, volas.NA]
    assert s.mask(cond["a"], masked).to_list() == [1, volas.NA, volas.NA]
    assert df.fillna(masked)["a"].to_list() == s.fillna(masked).to_list() == [1, 2, volas.NA]
    assert df.replace(2, masked)["a"].to_list() == [1, volas.NA, volas.NA]
    assert s.replace(masked, 3).to_list() == [1, 2, 3]
    s[[False, True, False]] = masked
    assert s.to_list() == [1, volas.NA, volas.NA]
    df.iloc[0:2, 0] = masked
    assert df["a"].to_list() == [volas.NA] * 3
    df.append({"a": masked})
    assert df["a"].to_list() == [volas.NA] * 4


def test_na_singleton_repr_and_bool():
    assert repr(volas.NA) == "<NA>"
    assert volas.NA is volas.NA
    with pytest.raises(TypeError):
        bool(volas.NA)


def test_int_shift_keeps_dtype_with_na():
    s = _int_na()
    assert s.dtype == "int64"
    assert s[0] is volas.NA
    assert s[1] == 1 and isinstance(s[1], np.int64)
    assert s.isna().to_numpy().tolist() == [True, False, False]
    assert s.notna().to_numpy().tolist() == [False, True, True]


def test_na_element_access_per_dtype():
    si = volas.DataFrame({"a": np.array([1, 2, 3], dtype=np.int32)})["a"].shift(1)
    assert si.dtype == "int32" and si[0] is volas.NA and si[1] == 1
    sb = (volas.DataFrame({"a": np.array([1, 0, 1], dtype=np.int64)})["a"] > 0).shift(1)
    assert sb.dtype == "bool" and sb[0] is volas.NA
    assert bool(sb[1]) is True  # the present cell is a real np.bool_


def test_na_to_numpy_and_to_list():
    s = _int_na()  # NA, 1, 2
    with pytest.raises(TypeError):
        s.to_numpy()
    with pytest.raises(TypeError):
        np.asarray(s)
    arr = s.to_numpy(na_value=-1)
    assert arr.dtype == np.int64
    assert arr.tolist() == [-1, 1, 2]
    arr = s.to_numpy(dtype="object")
    assert arr[0] is volas.NA and arr[1] == 1
    lst = s.to_list()
    assert lst[0] is volas.NA and lst[1] == 1


def test_na_reductions_skip_missing():
    s = _int_na()  # NA, 1, 2
    assert s.sum() == 3 and isinstance(s.sum(), np.int64)
    assert s.min() == 1 and s.max() == 2
    assert s.dropna().to_list() == [1, 2]


def test_na_fillna_promotes_only_when_needed():
    s = _int_na()  # NA, 1, 2
    assert s.fillna(0).to_list() == [0, 1, 2]
    assert s.fillna(0).dtype == "int64"
    assert s.fillna(2.5).dtype == "float64"  # a non-integral fill promotes to float


def test_na_directional_fill():
    s = _int_na()  # NA, 1, 2
    assert s.bfill().to_list() == [1, 1, 2]  # backfill the leading gap
    assert s.ffill()[0] is volas.NA  # nothing to carry forward into the leading gap
    assert s.ffill().dtype == "int64"


def test_na_diff_keeps_int():
    s = volas.DataFrame({"a": np.array([1, 3, 6], dtype=np.int64)})["a"].diff()
    assert s.dtype == "int64"
    assert s[0] is volas.NA and s[1] == 2 and s[2] == 3


def test_na_construction_from_none():
    # None in a list carries a missing value; int/bool keep their dtype + NA where
    # pandas 3.0 upcasts to float/object.
    s = volas.DataFrame({"a": [1, None, 3]})["a"]
    assert s.dtype == "int64"
    lst = s.to_list()
    assert lst[0] == 1 and lst[1] is volas.NA and lst[2] == 3
    assert s.sum() == 4
    b = volas.DataFrame({"a": [True, None, False]})["a"]
    assert b.dtype == "bool" and b[1] is volas.NA
    f = volas.DataFrame({"a": [1.5, None, 3.0]})["a"]
    assert f.dtype == "float64" and np.isnan(f.to_numpy()[1])
    # an all-None column, and a NaN-containing list, are float (NaN is a float value)
    assert volas.DataFrame({"a": [None, None]})["a"].dtype == "float64"
    assert volas.DataFrame({"a": [1, np.nan, 3]})["a"].dtype == "float64"
    # volas.NA itself in a list (round-tripping to_list output) is recognised too
    s2 = volas.DataFrame({"a": [1, volas.NA, 3]})["a"]
    assert s2.dtype == "int64" and s2.to_list()[1] is volas.NA
    rt = volas.DataFrame({"a": [1, None, 3]})["a"].to_list()  # contains volas.NA
    assert volas.DataFrame({"a": rt})["a"].to_list()[1] is volas.NA


def test_na_to_pandas_dtype_backend():
    df = volas.DataFrame({"i": [1, None, 3], "b": [True, None, False], "f": [1.5, None, np.nan]})
    nullable = df.to_pandas()
    assert str(nullable["i"].dtype) == "Int64"
    assert str(nullable["b"].dtype) == "boolean"
    assert str(nullable["f"].dtype) == "Float64"
    assert nullable["i"].isna().tolist() == [False, True, False]
    assert nullable["f"].isna().tolist() == [False, True, False]
    assert np.isnan(nullable["f"].iloc[2])
    nullable_explicit = df.to_pandas(dtype_backend="numpy_nullable")
    assert nullable_explicit.dtypes.tolist() == nullable.dtypes.tolist()
    f32 = volas.DataFrame({"x": np.array([1, 2, 3], dtype=np.float32)}).shift()
    assert str(f32.to_pandas()["x"].dtype) == "Float32"
    i32 = volas.DataFrame({"x": np.array([1, 2, 3], dtype=np.int32)}).shift()
    assert str(i32.to_pandas()["x"].dtype) == "Int32"
    numpy = df.to_pandas(dtype_backend="numpy")
    assert str(numpy["f"].dtype) == "float64"
    assert np.isnan(numpy["f"].to_numpy()[1:]).all()
    with pytest.raises(ValueError):
        df.to_pandas(dtype_backend="arrow")
    pytest.importorskip("pyarrow")
    arrow = df.to_pandas(dtype_backend="pyarrow")["f"].array.__arrow_array__()
    assert arrow.null_count == 1
    assert np.isnan(arrow[2].as_py())


def test_na_from_pandas_nullable_round_trip():
    import pandas as pd

    pdf = pd.DataFrame(
        {
            "i": pd.array([1, None, 3], dtype="Int64"),
            "b": pd.array([True, None, False], dtype="boolean"),
        }
    )
    v = volas.DataFrame.from_pandas(pdf)
    assert v["i"].dtype == "int64" and v["i"][1] is volas.NA
    assert v["b"].dtype == "bool" and v["b"][1] is volas.NA
    # lossless round-trip: volas int+NA -> pandas nullable -> volas int+NA
    orig = volas.DataFrame({"i": [1, None, 3]})
    rt = volas.DataFrame.from_pandas(orig.to_pandas(dtype_backend="numpy_nullable"))
    assert rt["i"].dtype == "int64"
    lst = rt["i"].to_list()
    assert lst[0] == 1 and lst[1] is volas.NA and lst[2] == 3


def test_na_astype_carries_validity():
    NA = volas.NA
    s = volas.DataFrame({"a": [1, None, 3]})["a"]  # int64 + NA
    # int -> int32 / bool keeps the missing cell (was: error / silently False)
    assert s.astype("int32").dtype == "int32"
    assert s.astype("int32").to_list() == [1, NA, 3]
    assert s.astype("bool").to_list() == [True, NA, True]
    # int -> float keeps NA as NaN
    assert np.isnan(s.astype("float64").to_numpy()[1])
    # a present out-of-range value still errors
    big = volas.DataFrame({"a": np.array([3_000_000_000], dtype=np.int64)})["a"]
    with pytest.raises(Exception):
        big.astype("int32")


def test_na_bool_logic_kleene():
    NA = volas.NA
    b = volas.DataFrame({"a": [True, None, False]})["a"]  # T, NA, F
    # ~ propagates NA (was silently !placeholder -> True)
    assert (~b).to_list() == [False, NA, True]
    # & / | use Kleene three-valued logic
    assert (b & True).to_list() == [True, NA, False]  # NA & True  = NA
    assert (b & False).to_list() == [False, False, False]  # NA & False = False
    assert (b | True).to_list() == [True, True, True]  # NA | True  = True
    assert (b | False).to_list() == [True, NA, False]  # NA | False = NA
    assert (b ^ True).to_list() == [False, NA, True]  # XOR is NA if either is NA
    # a dense mask is unchanged
    import numpy as np

    c = volas.DataFrame({"a": np.arange(5.0)})["a"]
    assert ((c > 1) & (c < 3)).to_list() == [False, False, True, False, False]


def test_na_str_column():
    NA = volas.NA
    s = volas.DataFrame({"a": ["x", None, "z"]})["a"]
    assert s.dtype == "str"
    assert s.to_list() == ["x", NA, "z"]
    assert s[1] is NA
    assert s.isna().to_numpy().tolist() == [False, True, False]
    assert s.dropna().to_list() == ["x", "z"]
    assert s.shift(1).to_list() == [NA, "x", NA]
    arr = s.to_numpy()  # object array with None at the missing cell
    assert arr[0] == "x" and arr[1] is volas.NA
    assert "<NA>" in repr(s)
    # round-trip through a pandas nullable string column
    import pandas as pd

    pdf = pd.DataFrame({"a": pd.array(["x", None, "z"], dtype="string")})
    v = volas.DataFrame.from_pandas(pdf)
    assert v["a"].dtype == "str" and v["a"][1] is NA


def test_na_str_directional_fill():
    # Regression: a str column with a hole used to panic in Column::fill_dir
    # (`unreachable!("str has no missing value")`). str now fills like every dtype.
    NA = volas.NA

    def col(vals):
        return volas.DataFrame({"a": vals})["a"]

    # ffill carries the last valid value forward; a leading gap stays NA
    assert col(["x", None, None, "z"]).ffill().to_list() == ["x", "x", "x", "z"]
    assert col([None, "a", None]).ffill().to_list() == [NA, "a", "a"]
    # bfill carries the next valid value back; a trailing gap stays NA
    assert col(["x", None, None, "z"]).bfill().to_list() == ["x", "z", "z", "z"]
    assert col([None, "a", None]).bfill().to_list() == ["a", "a", NA]
    # a fully-missing str column fills to itself; a dense column is unchanged
    all_na = volas.DataFrame({"a": ["x", "y"]})["a"].shift(2)  # [NA, NA], still str
    assert all_na.dtype == "str" and all_na.ffill().to_list() == [NA, NA]
    assert col(["a", "b"]).bfill().to_list() == ["a", "b"]
    # dtype is preserved throughout
    assert col(["x", None, "z"]).ffill().dtype == "str"


def test_na_display_symbol():
    # Every dtype prints a missing cell as the single <NA> symbol — a float NaN,
    # an int/bool/str NA, and a datetime NaT all render identically (storage and
    # element access stay dtype-specific; only the console display is unified).
    assert "<NA>" in repr(volas.DataFrame({"a": [1, None, 3]})["a"])
    assert "<NA>" in repr(volas.DataFrame({"a": [True, None, False]})["a"])
    f = repr(volas.DataFrame({"a": [1.5, None, 3.0]})["a"])
    assert "<NA>" in f and "NaN" not in f
    sd = repr(
        volas.DataFrame(
            {"a": np.array(["2021-01-01", "NaT", "2021-01-03"], dtype="datetime64[ns]")}
        )["a"]
    )
    assert "<NA>" in sd and "NaT" not in sd  # NaT no longer renders as a garbage date
    # a user-supplied na_rep overrides the default for every dtype, uniformly
    assert "NULL" in volas.DataFrame({"a": [1.5, None, 3.0]}).to_string(na_rep="NULL")


# --- one admission for every scalar operand and key ------------------------------------
# A masked NumPy scalar still holds a value, which NumPy hands to `__index__` /
# `__float__`: it is a missing value wherever volas reads an operand or a key, never
# that hidden value; an integer past int64 is never silently rounded.

_HIDDEN = np.ma.array(99, mask=True)


@pytest.mark.filterwarnings("error:Warning.*converting a masked element to nan:UserWarning")
@pytest.mark.parametrize("masked", [_HIDDEN, np.ma.masked], ids=["masked-int", "masked-constant"])
def test_masked_scalar_operand_is_missing_in_arithmetic(masked):
    s = volas.DataFrame({"a": [1, 99]})["a"]
    for result in (s + masked, masked + s, s - masked, s * masked, s // masked, masked // s):
        assert result.dtype == "int64"
        assert result.to_list() == [volas.NA, volas.NA]
    assert (s / masked).isna().to_list() == [True, True]


@pytest.mark.filterwarnings("error:Warning.*converting a masked element to nan:UserWarning")
def test_masked_scalar_is_never_compared_by_its_hidden_value():
    df = volas.DataFrame({"a": [1, 99]})
    s = df["a"]
    dates = volas.DataFrame({"t": np.array(["1970-01-01"], dtype="datetime64[ns]")})["t"]
    hidden_epoch = np.ma.array(0, mask=True)
    for compare in (lambda: s == _HIDDEN, lambda: s != _HIDDEN, lambda: df == _HIDDEN,
                    lambda: s.between(np.ma.array(1, mask=True), np.ma.array(100, mask=True)),
                    lambda: dates == hidden_epoch, lambda: s == volas.NA, lambda: s == None):  # noqa: E711
        result = compare()
        if isinstance(result, volas.DataFrame):
            result = result["a"]
        assert result.dtype == "bool"
        assert all(value is volas.NA for value in result.to_list())
    with pytest.raises(ValueError, match="masked value is not a valid timestamp"):
        volas.Timestamp(hidden_epoch)
    with pytest.raises(TypeError, match="Timestamp operand"):
        volas.Timestamp("2024-01-01") + np.ma.array(5, mask=True)
    labelled = volas.DataFrame({"a": [1, 2]}, index=[0, 99])
    with pytest.raises(ValueError, match="masked value is not a valid timestamp"):
        labelled.loc[_HIDDEN]


def test_integer_operand_past_int64_is_exact_or_raises():
    s = volas.DataFrame({"a": [1, 99]})["a"]
    for big in (2**63 + 1, -(2**63) - 3):
        with pytest.raises(ValueError, match="not exactly representable"):
            s + big
        with pytest.raises(ValueError, match="not exactly representable"):
            big - s
    assert (s + 2**63).to_list() == [2.0**63 + 1, 2.0**63 + 99]  # float64 holds 2**63 itself
    assert (s + np.uint64(2**63)).dtype == "float64"
    assert (s + 0.5).to_list() == [1.5, 99.5]


def test_masked_scalar_is_no_position():
    df = volas.DataFrame({"a": [1, 99, 7]})
    s = df["a"]
    zero = np.ma.array(0, mask=True)
    for read in (lambda: s[zero], lambda: s.iloc[zero], lambda: df.iloc[zero], lambda: df.iloc[[zero]],
                 lambda: df.iloc[[1, zero]], lambda: s[zero:2], lambda: s[0:zero], lambda: s[::zero],
                 lambda: df.iloc[zero:2], lambda: df.iloc[:, zero], lambda: df.iloc[:, zero:1],
                 lambda: df.iloc[0, [zero]], lambda: df.iat[zero, 0]):
        with pytest.raises(TypeError, match="masked value is not a position"):
            read()
    for write in ("s", "iloc-columns"):
        with pytest.raises(TypeError, match="masked value is not a position"):
            if write == "s":
                s[zero] = 5
            else:
                df.iloc[0, zero] = 5
    assert s.to_list() == df["a"].to_list() == [1, 99, 7]
    # an unmasked 0-d array and a plain int64 array are positions
    assert s[np.ma.array(2, mask=False)] == 7
    assert df.iloc[np.array([2, 0])]["a"].to_list() == [7, 1]
    with pytest.raises(IndexError):
        df.iloc[np.array([2**62, -(2**62)])]
    with pytest.raises(TypeError):
        df.iloc[[0, "a"]]
    with pytest.raises(TypeError, match="cannot be interpreted as an integer"):
        df.iloc[0, "a"] = 5


@pytest.mark.parametrize(
    "cells, expected",
    [
        ([1, _HIDDEN], [1, volas.NA]),
        ([1, volas.NA], [1, volas.NA]),
        ([1.5, None], [1.5, np.nan]),
        (range(3), [0, 1, 2]),
    ],
    ids=["masked", "volas-NA", "none", "range"],
)
def test_every_sequence_of_cells_is_admitted_as_a_list(cells, expected):
    from collections import deque

    for sequence in (list(cells), tuple(cells), deque(cells)):
        column = volas.DataFrame({"a": sequence})["a"]
        assert column.isna().to_list() == [v is volas.NA or v != v for v in expected]
        assert column.dropna().to_list() == [v for v in expected if v is not volas.NA and v == v]


@pytest.mark.parametrize(
    "cells, error",
    [
        ([2**63, 2**63 + 1], OverflowError),
        ([__import__("decimal").Decimal("1.23")], TypeError),
        ([1.0, (1 << 53) + 1], volas.errors.PrecisionLossError),
        ([1, 1j], TypeError),
    ],
    ids=["past-int64", "decimal", "inexact-mixed", "complex"],
)
def test_every_sequence_of_cells_passes_the_list_guards(cells, error):
    from collections import deque

    for sequence in (list(cells), tuple(cells), deque(cells)):
        with pytest.raises(error):
            volas.DataFrame({"a": sequence})
    # not a sequence: one value, or no cells at all
    for value in ("abc", (x for x in cells), {1: 1}.values(), np.array(5)):
        with pytest.raises(TypeError, match="column values must be"):
            volas.DataFrame({"a": value})


def test_bitwise_ops_with_0d_masked_scalars():
    sb = volas.DataFrame({"b": [True, False]})["b"]
    si = volas.DataFrame({"i": [1, 2]})["i"]
    si32 = volas.DataFrame({"i": np.array([1, 2], dtype=np.int32)})["i"]

    for res in (sb & np.ma.masked, np.ma.masked & sb):
        assert res.dtype == "bool" and res.to_list() == [volas.NA, False]
    for res in (sb | np.ma.masked, np.ma.masked | sb):
        assert res.dtype == "bool" and res.to_list() == [True, volas.NA]
    for res in (sb ^ np.ma.masked, np.ma.masked ^ sb):
        assert res.dtype == "bool" and res.to_list() == [volas.NA, volas.NA]
    for s in (si, si32):
        for res in (s & np.ma.masked, np.ma.masked & s,
                    s | np.ma.masked, np.ma.masked | s,
                    s ^ np.ma.masked, np.ma.masked ^ s):
            assert res.dtype == s.dtype
            assert res.to_list() == [volas.NA, volas.NA]

    for s, mask in ((sb, np.ma.array(True, mask=True, dtype=bool)),
                    (si, np.ma.array(1, mask=True, dtype=np.int64)),
                    (si32, np.ma.array(1, mask=True, dtype=np.int32))):
        for result in (s ^ mask, mask ^ s):
            assert result.dtype == s.dtype
            assert result.to_list() == [volas.NA, volas.NA]

    non_bitwise = [
        np.ma.array(object(), mask=True, dtype=object),
        np.ma.array(1.0, mask=True, dtype="float64"),
        np.ma.array(1.0, mask=True, dtype="float32"),
        np.ma.array("x", mask=True, dtype="U4"),
        np.ma.array(b"x", mask=True, dtype="S4"),
        np.ma.array(1 + 2j, mask=True, dtype="complex128"),
    ]
    for s in (sb, si, si32):
        for bad in non_bitwise:
            for op in (lambda a, b: a & b, lambda a, b: b & a,
                       lambda a, b: a | b, lambda a, b: b | a,
                       lambda a, b: a ^ b, lambda a, b: b ^ a):
                with pytest.raises(volas.errors.DTypeError):
                    op(s, bad)

    with pytest.raises(volas.errors.DTypeError):
        _ = sb & np.ma.array(1, mask=True, dtype="int64")
    with pytest.raises(volas.errors.DTypeError):
        _ = si & np.ma.array(True, mask=True, dtype="bool")
