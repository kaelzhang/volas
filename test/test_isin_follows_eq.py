"""isin follows == admission (isin([a, b]) means '== a or == b') on Series and DataFrame."""

import pickle

import numpy as np
import pandas as pd
import pytest

from volas import NA, DataFrame, DTypeError, PrecisionLossError, Timestamp, to_datetime


def test_datetime_isin_parses_text_like_eq():
    s = to_datetime(["2024-01-01 00:00:00", "2024-01-01 00:00:05.123456789", None])
    # Exact text match and offset-aware text (identical tz handling to ==)
    assert s.isin(["2024-01-01 00:00:00"]).to_list() == [True, False, False]
    assert s.isin(["2024-01-01 08:00:00+08:00"]).to_list() == [True, False, False]
    assert s.isin(["2024-01-01 00:00:05.123456789000"]).to_list() == [False, True, False]
    # Sub-nanosecond text never matches (does not raise PrecisionLossError)
    assert s.isin(["2024-01-01 00:00:05.1234567895"]).to_list() == [False, False, False]
    assert s.isin(["2024-01-01 00:00:00", "2024-01-01 00:00:05.1234567895"]).to_list() == [True, False, False]
    # NaT text matches missing datetime cells
    assert s.isin(["NaT"]).to_list() == [False, False, True]
    # Mixed datetime text and Timestamp / NaT in one list
    assert s.isin(["2024-01-01 00:00:00", Timestamp("2024-01-01 00:00:05.123456789")]).to_list() == [True, True, False]
    assert s.isin(["2024-01-01 00:00:00", pd.NaT]).to_list() == [True, False, True]
    # Unparseable text raises ValueError as == does
    with pytest.raises(ValueError):
        s.isin(["not-a-date"])
    with pytest.raises(ValueError):
        s.isin(["2024-01-01", "not-a-date"])

    # DataFrame.isin follows the same rules on datetime columns
    df = DataFrame({"t": s})
    assert df.isin(["2024-01-01 08:00:00+08:00"])["t"].to_list() == [True, False, False]
    assert df.isin(["2024-01-01 00:00:05.1234567895"])["t"].to_list() == [False, False, False]
    with pytest.raises(ValueError):
        df.isin(["not-a-date"])


def test_datetime_isin_rejects_integers():
    s = to_datetime(["1970-01-01", None])
    df = DataFrame({"t": s})
    with pytest.raises(DTypeError):
        s.isin([0])
    with pytest.raises(DTypeError):
        df.isin([0])
    mixed = DataFrame({"n": [0, 1], "t": s})
    with pytest.raises(DTypeError):
        mixed.isin([0])


@pytest.mark.parametrize("values,dtype", [
    (np.array([1.0, 2.0], dtype=np.float64), "float64"),
    (np.array([1.0, 2.0], dtype=np.float32), "float32"),
    (np.array([1, 2], dtype=np.int64), "int64"),
    (np.array([1, 2], dtype=np.int32), "int32"),
], ids=["float64", "float32", "int64", "int32"])
def test_numeric_isin_rejects_text(values, dtype):
    df = DataFrame({"x": values})
    assert df.dtypes["x"] == dtype
    with pytest.raises(DTypeError):
        df["x"].isin(["1"])
    with pytest.raises(DTypeError):
        df.isin(["1"])


@pytest.mark.parametrize("probe", [[1], [1.5], [True]], ids=["int", "float", "bool"])
def test_utf8_isin_rejects_numbers(probe):
    df = DataFrame({"s": ["1", "a", None]})
    with pytest.raises(DTypeError):
        df["s"].isin(probe)
    with pytest.raises(DTypeError):
        df.isin(probe)
    mixed = DataFrame({"n": [1, 2, 3], "s": ["1", "a", None]})
    with pytest.raises(DTypeError):
        mixed.isin(probe)


def test_isin_preserves_numeric_and_bool_equality_and_empty_and_missing():
    df = DataFrame({
        "i64": np.array([0, 1, 2], dtype=np.int64),
        "i32": np.array([0, 1, 2], dtype=np.int32),
        "f64": np.array([0.0, 1.0, 2.5], dtype=np.float64),
        "f32": np.array([0.0, 1.0, 2.5], dtype=np.float32),
        "b": [False, True, False],
    })
    assert df["i64"].isin([1.0, 2.5]).to_list() == [False, True, False]
    assert df["f64"].isin([1, 2]).to_list() == [False, True, False]
    assert df["b"].isin([1, 0.0]).to_list() == [True, True, True]
    assert df["i32"].isin([True]).to_list() == [False, True, False]
    frame_res = df.isin([1.0, False])
    assert frame_res["i64"].to_list() == [True, True, False]
    assert frame_res["f32"].to_list() == [True, True, False]
    assert frame_res["b"].to_list() == [True, True, True]
    # Empty probe is always all False; untyped [None]/[NA] matches missing in every dtype
    s_str = DataFrame({"s": ["a", None]})["s"]
    s_dt = to_datetime(["2024-01-01", None])
    assert s_str.isin([]).to_list() == [False, False]
    assert s_dt.isin([]).to_list() == [False, False]
    assert s_str.isin([NA]).to_list() == [False, True]
    assert s_dt.isin([None]).to_list() == [False, True]


def test_isin_beyond_int64_follows_eq():
    int_col = DataFrame({"x": np.array([0, 1, (1 << 63) - 1], dtype=np.int64)})["x"]
    # int column vs 2**63 and 2**70: exact float64, never equals any i64; == and isin agree
    for big in (2**63, 2**70):
        assert int_col.isin([big]).to_list() == (int_col == big).to_list()
        assert int_col.isin([big]).to_list() == [False, False, False]
    # Mixed in-range i64 and beyond-i64 exact float64 keeps exact i64::MAX distinct from 2**63
    assert int_col.isin([(1 << 63) - 1, 2**63]).to_list() == [False, False, True]
    assert int_col.isin([1, 2**70]).to_list() == [False, True, False]

    # float column with 2.0**63 vs 2**63 -> True (matches ==)
    flt_col = DataFrame({"x": np.array([1.0, float(2**63), float(2**70)], dtype=np.float64)})["x"]
    assert flt_col.isin([2**63]).to_list() == (flt_col == 2**63).to_list() == [False, True, False]
    assert flt_col.isin([2**63, 2**70]).to_list() == [False, True, True]

    # Inexact integer beyond int64 (2**63 + 1) raises PrecisionLossError in both == and isin
    for s in (int_col, flt_col):
        with pytest.raises(PrecisionLossError):
            _ = s == (2**63 + 1)
        with pytest.raises(PrecisionLossError):
            s.isin([2**63 + 1])

    # DataFrame.isin follows the same rules across int64 and float64 columns
    df = DataFrame({
        "i": np.array([1, (1 << 63) - 1], dtype=np.int64),
        "f": np.array([1.0, float(2**63)], dtype=np.float64),
    })
    res = df.isin([2**63])
    assert res["i"].to_list() == [False, False]
    assert res["f"].to_list() == [False, True]
    with pytest.raises(PrecisionLossError):
        df.isin([2**63 + 1])

    # NumPy uint64 array: exact float64 values match by value, inexact raise PrecisionLossError
    u64_exact = np.array([1, 2**63], dtype=np.uint64)
    assert int_col.isin(u64_exact).to_list() == [False, True, False]
    assert flt_col.isin(u64_exact).to_list() == [True, True, False]
    df_u64 = df.isin(u64_exact)
    assert df_u64["i"].to_list() == [True, False]
    assert df_u64["f"].to_list() == [True, True]

    u64_inexact = np.array([2**63 + 1], dtype=np.uint64)
    with pytest.raises(PrecisionLossError):
        int_col.isin(u64_inexact)
    with pytest.raises(PrecisionLossError):
        flt_col.isin(u64_inexact)
    with pytest.raises(PrecisionLossError):
        df.isin(u64_inexact)

    # Mixed list with incompatible type raises what == raises per element (DTypeError)
    with pytest.raises(DTypeError):
        int_col.isin([1, "a"])
    with pytest.raises(DTypeError):
        DataFrame({"s": ["a", "b"]})["s"].isin(["a", 1])
    with pytest.raises(DTypeError):
        DataFrame({"s": ["a", "b"]})["s"].isin(u64_exact)


def test_isin_uint64_swapped_and_strided_layouts():
    swapped_u8 = np.dtype("uint64").newbyteorder("S")
    int_col = DataFrame({"x": np.array([0, 1, (1 << 63) - 1], dtype=np.int64)})["x"]
    flt_col = DataFrame({"x": np.array([1.0, float(2**63), float(2**64 - 2048)], dtype=np.float64)})["x"]

    # Mixed <= i64::MAX and exact > i64::MAX across swapped, reversed, and strided views
    mixed_swapped = np.array([1, 2**63], dtype=swapped_u8)
    for arr in (mixed_swapped, mixed_swapped[::-1]):
        assert int_col.isin(arr).to_list() == [False, True, False]
        assert flt_col.isin(arr).to_list() == [True, True, False]

    # All > i64::MAX exact (f64_count == len, i64_count == 0) in swapped + zero-stride
    big_swapped = np.broadcast_to(np.array([2**63], dtype=swapped_u8), (4,))
    assert int_col.isin(big_swapped).to_list() == [False, False, False]
    assert flt_col.isin(big_swapped).to_list() == [False, True, False]

    # Inexact > i64::MAX in swapped layout raises PrecisionLossError
    inexact_swapped = np.array([2**63 + 1], dtype=swapped_u8)
    with pytest.raises(PrecisionLossError):
        int_col.isin(inexact_swapped)
    with pytest.raises(PrecisionLossError):
        flt_col.isin(inexact_swapped)



def test_pandas_object_series_treats_numpy_float_nans_as_missing():
    nans = [np.float64("nan"), np.float32("nan"), np.float16("nan")]
    cases = [
        (DataFrame({"x": ["hit", "miss", None]})["x"], "hit"),
        (DataFrame({"x": [1.0, float("nan"), None]}, dtype="float64")["x"], 1.0),
        (to_datetime(["2024-01-01", "2024-01-02", None]), pd.Timestamp("2024-01-01")),
    ]
    for values, hit in cases:
        df = DataFrame({"x": values})
        probes = pd.Series([hit, *nans], dtype=object)
        assert DataFrame({"x": probes})["x"].isna().to_list() == [False, True, True, True]
        assert values.isin(probes).to_list() == [True, False, True]
        assert df.isin(probes)["x"].to_list() == [True, False, True]


def test_pandas_object_extension_probes_keep_scalar_missing_semantics():
    probes = [
        pd.arrays.NumpyExtensionArray(np.array(["match", np.float32("nan")], dtype=object)),
        pd.Categorical(["match", None], categories=pd.Index(["match"], dtype=object)),
        pd.arrays.SparseArray(
            ["match", np.nan], dtype=pd.SparseDtype(np.dtype("object"), np.nan)
        ),
    ]
    df = DataFrame({"x": ["match", "different", None]})
    for probe in probes:
        assert df["x"].isin(probe).to_list() == [True, False, True]
        assert df.isin(probe)["x"].to_list() == [True, False, True]


def test_pandas_uint64_extension_probes_preserve_exact_integers_and_missing_codes():
    wide = np.array([2**53 + 1, 2**63], dtype=np.uint64)
    categories = pd.Index(wide)
    categorical = pd.Categorical.from_codes([0, 1, -1], categories)
    sparse = pd.arrays.SparseArray(wide, fill_value=np.uint64(0))
    numeric = DataFrame({"x": [2**53, 2**53 + 1, 1, None]}, dtype="int64")
    floats = DataFrame({"x": [float(2**53), float(2**63), float("nan"), None]}, dtype="float64")
    for probe in [categorical, pd.Series(categorical), pd.CategoricalIndex(categorical), sparse]:
        has_missing = probe is not sparse
        for df, expected in [
            (numeric, [False, True, False, has_missing]),
            (floats, [False, True, False, has_missing]),
        ]:
            assert df["x"].isin(probe).to_list() == expected
            assert df.isin(probe)["x"].to_list() == expected

    inexact = np.array([2**63 + 1], dtype=np.uint64)
    for probe in [pd.Categorical(inexact), pd.arrays.SparseArray(inexact, fill_value=np.uint64(0))]:
        with pytest.raises(PrecisionLossError):
            numeric["x"].isin(probe)
        with pytest.raises(PrecisionLossError):
            numeric.isin(probe)


@pytest.mark.parametrize("probe", [
    np.int64(1),
    np.str_("a"),
    np.float32(1.0),
    np.bool_(True),
    np.datetime64("2024-01-01"),
    np.array(1),
    np.array([[1]]),
    np.ma.masked,
    pd.period_range("2020", periods=2, freq="Y"),
    pd.interval_range(0, 2),
], ids=[
    "numpy-int", "numpy-text", "numpy-float", "numpy-bool", "numpy-datetime",
    "zero-dimensional", "two-dimensional", "masked-scalar", "period-index", "interval-index",
])
def test_isin_rejects_scalar_multidimensional_and_unsupported_index_probes(probe):
    df = DataFrame({"x": [1, None]})
    for target in (df["x"], df):
        with pytest.raises(TypeError, match=r"passed to isin\(\), got"):
            target.isin(probe)


class _ArrowCapsules:
    def __init__(self, array):
        self._array = array

    def __arrow_c_array__(self, requested_schema=None):
        return self._array.__arrow_c_array__(requested_schema)


def test_arrow_null_probes_match_only_missing_rows_and_empty_probes_match_none():
    pa = pytest.importorskip("pyarrow")
    df = DataFrame({
        "s": ["a", None, "b"],
        "t": to_datetime(["2024-01-01", None, "2024-01-02"]),
        "i": [1, None, 2],
        "f": [float("nan"), None, 2.0],
        "b": [True, None, False],
    })
    for rows, expected in [(2, [False, True, False]), (0, [False, False, False])]:
        array = pa.nulls(rows)
        dictionary = pa.DictionaryArray.from_arrays(
            pa.array([0] * rows, type=pa.int8()), pa.nulls(1),
        )
        probes = [
            array, _ArrowCapsules(array), pa.chunked_array([array], type=pa.null()),
            dictionary, _ArrowCapsules(dictionary), pa.chunked_array([dictionary]),
            pd.array([None] * rows, dtype=pd.ArrowDtype(pa.null())),
        ]
        if rows == 0:
            probes.append(pa.chunked_array([], type=pa.null()))
        for probe in probes:
            frame_result = df.isin(probe)
            for name in ("s", "t", "i", "f", "b"):
                assert df[name].isin(probe).to_list() == expected
                assert frame_result[name].to_list() == expected


def _trailing_observation_means(values, period):
    previous = []
    result = []
    for value in values:
        if value is None:
            result.append(np.nan)
            continue
        previous.append(value)
        result.append(sum(previous[-period:]) / period if len(previous) >= period else np.nan)
    return np.asarray(result)


def test_bounded_sparse_pivot_chain_survives_lossless_widening():
    high = [
        119, 115, 119, 112, 113, 118, 111, 110, 113, 116, 111, 118, 113,
        112, 115, 118, 118, 118, 113, 110, 117, 117, 117, 110, 110, 120, 110,
    ]
    directive = "ma:3@(pivothigh:1,1)"
    frame = DataFrame({"high": np.array(high[:20], dtype=np.int64)},
                      window=6, max_lookback=[directive])
    pivots = [None, None] + [
        middle if left < middle > right else None
        for left, middle, right in zip(high, high[1:], high[2:])
    ]
    expected = _trailing_observation_means(pivots, 3)
    np.testing.assert_array_equal(frame[directive].to_numpy(), expected[14:20])
    frame.append(DataFrame({"high": np.array(high[20:25], dtype=np.int64)}))
    np.testing.assert_array_equal(frame[directive].to_numpy(), expected[19:25])

    frame["high"] = frame["high"].astype("float64")
    assert frame.dtypes["high"] == "float64"
    frame.fulfill()
    assert frame.ready
    np.testing.assert_array_equal(frame[directive].to_numpy(), expected[19:25])

    frame.append(DataFrame({"high": np.array(high[25:], dtype=np.float64)}))
    np.testing.assert_array_equal(frame[directive].to_numpy(), expected[-6:])


def _ema_three(values):
    ema = [None, None, sum(values[:3]) / 3]
    for value in values[3:]:
        ema.append((ema[-1] + value) / 2)
    return ema


@pytest.mark.parametrize("directive", ["ma:2@(ema:3)", "ema:3 > ma:3"])
def test_bounded_recursive_chain_survives_exact_integer_narrowing(directive):
    close = [*range(1, 21), 31, 20, 12]
    ema = _ema_three(close)
    if directive == "ma:2@(ema:3)":
        expected = _trailing_observation_means(ema, 2)
    else:
        means = _trailing_observation_means(close, 3)
        expected = np.asarray([value is not None and value > mean for value, mean in zip(ema, means)])
    frame = DataFrame({"close": np.array(close[:20], dtype=np.int64)},
                      window=6, max_lookback=[directive])
    np.testing.assert_array_equal(frame[directive].to_numpy(), expected[14:20])

    frame["close"] = frame["close"].astype("int32")
    assert frame.dtypes["close"] == "int32"
    np.testing.assert_array_equal(frame[directive].to_numpy(), expected[14:20])

    frame.append(DataFrame({"close": np.array(close[20:], dtype=np.int32)}))
    np.testing.assert_array_equal(frame[directive].to_numpy(), expected[-6:])


def test_fulfill_clears_the_write_staleness_cause_before_the_next_append():
    frame = DataFrame({"close": np.arange(1, 9, dtype=np.float64)})
    directive = "ema:3"
    np.testing.assert_array_equal(frame[directive].to_numpy()[2:], [2, 3, 4, 5, 6, 7])
    frame.iloc[2, 0] = 30.0
    with pytest.raises(ValueError, match="after a column write"):
        frame.to_numpy()
    state = frame.__reduce__()[1][0]
    assert state["version"] == 9 and isinstance(state["continuation"], bytes)
    with pytest.raises(ValueError, match="after a column write"):
        pickle.loads(pickle.dumps(frame)).to_numpy()

    frame.fulfill()
    assert frame.ready
    assert pickle.loads(pickle.dumps(frame)).ready

    frame.append({"close": 10.0})
    with pytest.raises(ValueError, match="after an append"):
        frame.to_numpy()
    with pytest.raises(ValueError, match="after an append"):
        pickle.loads(pickle.dumps(frame)).to_numpy()
    frame.fulfill()
    result = frame[directive].to_numpy()
    assert np.isnan(result[:2]).all()
    np.testing.assert_array_equal(result[2:], _ema_three([1, 2, 30, 4, 5, 6, 7, 8, 10])[2:])



def test_arrow_uint64_probes_use_exact_values_and_dictionary_validity():
    pa = pytest.importorskip("pyarrow")
    boundary = 2**63
    frame = DataFrame({"i": [boundary - 1, 1, None], "f": [float(boundary), 1.0, None]})

    def assert_matches(probe):
        expected = {"i": [True, False, True], "f": [True, False, True]}
        result = frame.isin(probe)
        for column, booleans in expected.items():
            assert result[column].to_list() == booleans
            assert frame[column].isin(probe).to_list() == booleans

    valid = pa.array([boundary - 1, boundary, boundary + 1], mask=[False, False, True],
                     type=pa.uint64())
    dictionary = pa.DictionaryArray.from_arrays(
        pa.array([0, 1, 2, None], type=pa.int8()), valid,
    )
    for array in (valid, dictionary):
        for probe in (array, _ArrowCapsules(array), pa.chunked_array([array[:1], array[1:]])):
            assert_matches(probe)
    assert_matches(pd.array([boundary - 1, boundary, None], dtype=pd.ArrowDtype(pa.uint64())))

    inexact = pa.array([boundary + 1], type=pa.uint64())
    for array in (inexact, pa.DictionaryArray.from_arrays(pa.array([0], type=pa.int8()), inexact)):
        for probe in (array, _ArrowCapsules(array), pa.chunked_array([array])):
            with pytest.raises(PrecisionLossError):
                frame.isin(probe)
            with pytest.raises(PrecisionLossError):
                frame["f"].isin(probe)


def test_declared_arrow_nullability_preserves_dtype_and_nat_scope():
    pa = pytest.importorskip("pyarrow")
    text = DataFrame({"x": ["NaT", None]})
    dates = DataFrame({"x": to_datetime(["2024-01-01", None])})
    for frame, expected in [(text, [True, False]), (dates, [False, True])]:
        assert frame.isin(["NaT"])["x"].to_list() == expected
        assert frame["x"].isin(["NaT"]).to_list() == expected
    for array in (pa.array([None], type=pa.int64()), pa.array([], type=pa.int64())):
        for probe in (array, _ArrowCapsules(array), pa.chunked_array([array])):
            with pytest.raises(DTypeError):
                text.isin(probe)
            with pytest.raises(DTypeError):
                dates["x"].isin(probe)


def test_isin_refuses_utf8_capacity_before_encoding_or_parsing(host_cap_library):
    import os
    from test.host_cap import run_capped

    result = run_capped("""
        import sys
        from volas import DataFrame, to_datetime
        assert cap == 524_288
        text_frame = DataFrame({"x": ["other", None]})
        date_frame = DataFrame({"x": to_datetime(["2024-01-01", None])})
        for target in (text_frame, text_frame["x"], date_frame, date_frame["x"]):
            valid_utf8 = "é" * 525_000
            # The Latin-1 Python object has no UTF-8 cache yet. An attempted
            # UTF-8 view would add 1_050_001 bytes to it before a refusal.
            before = sys.getsizeof(valid_utf8)
            assert before < 1_050_001
            for value in (valid_utf8, valid_utf8 + chr(0xD800)):
                size = sys.getsizeof(value)
                try:
                    target.isin([value])
                except MemoryError as error:
                    assert "isin values" in str(error)
                else:
                    raise AssertionError("probe exceeded the cap")
                assert sys.getsizeof(value) == size
            assert sys.getsizeof(valid_utf8) == before
        try:
            date_frame.isin(["not an instant"])
        except ValueError:
            pass
        else:
            raise AssertionError("invalid datetime text was accepted")
    """, host_cap_library, pages=524_288 // os.sysconf("SC_PAGE_SIZE"))
    assert result[0] == 0 and not result[-1], result[2]



def test_isin_uses_its_admission_role_for_numpy_and_arrow_inputs(host_cap_library):
    import os
    from test.host_cap import run_capped

    result = run_capped("""
        import numpy as np
        import pyarrow as pa
        from volas import DataFrame
        data = np.arange(cap // 8 + 1, dtype=np.int64)
        assert data.nbytes == cap + 8 and cap == 524_288
        frame = DataFrame({"x": [0, 1]})
        for probe in (data, pa.array(data)):
            for target in (frame, frame["x"]):
                try:
                    target.isin(probe)
                except MemoryError as error:
                    assert "isin values" in str(error) and str(cap) in str(error), error
                else:
                    raise AssertionError("probe layout exceeded the host ceiling")
    """, host_cap_library, pages=524_288 // os.sysconf("SC_PAGE_SIZE"))
    assert result[0] == 0 and not result[-1], result[2]


def test_large_unicode_probe_pricing_has_bounded_reuse_storage(host_cap_library):
    import os

    from test.host_cap import run_capped

    result = run_capped("""
        from volas import DataFrame, to_datetime

        assert cap == 524_288
        frame = DataFrame({"x": to_datetime(["2024-01-01", None])})
        distinct = ["é" * 257 + str(i) for i in range(66_000)]
        repeated = [distinct[0]] * len(distinct)
        distinct[-1] = repeated[-1] = "é" * 66_000
        for target in (frame["x"], frame):
            for values in (distinct, repeated):
                before = [value.__sizeof__() for value in values]
                try:
                    target.isin(values)
                except MemoryError as error:
                    assert "isin values" in str(error)
                else:
                    raise AssertionError("oversized malformed dates were admitted")
                assert [value.__sizeof__() for value in values] == before
        assert frame["x"].isin(["2024-01-01", "NaT"]).to_list() == [True, True]
    """, host_cap_library, pages=524_288 // os.sysconf("SC_PAGE_SIZE"))
    assert result[0] == 0 and not result[-1], result[2]


def test_numeric_membership_joins_exact_integer_keys_and_the_missing_symbol():
    frame = DataFrame({"c": [3, 1, 3, None, 1, 2]})
    probes = DataFrame({"probe": [1.0, None]})["probe"]
    expected = [False, True, False, True, True, False]
    assert frame["c"].isin(probes).to_list() == expected
    assert frame.isin(probes)["c"].to_list() == expected
