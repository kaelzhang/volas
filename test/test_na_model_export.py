"""Export contracts for independent NA and IEEE NaN."""

import copy
import math
import pickle
import re

import numpy as np
import pytest

from volas import NA, DataFrame, DirectiveValueError, Series, errors, read_csv


BIG = 2**53 + 1


def series_of(values, dtype=None, name="x"):
    return DataFrame({name: values}, dtype=dtype)[name]


def mixed_float(dtype="float64"):
    values = np.array([1.5, 99.0, np.nan], dtype=dtype)
    return np.ma.array(values, mask=[False, True, False])


def assert_cells(values):
    first, missing, nan = values
    assert first == 1.5
    assert missing is NA
    assert type(nan) is float and math.isnan(nan)


@pytest.mark.parametrize(("dtype", "first"), [("int64", BIG), ("int32", 7), ("bool", True)])
@pytest.mark.parametrize("owner", ["series", "frame", "row"])
def test_nullable_discrete_exports_require_an_explicit_target(dtype, first, owner):
    series = series_of([first, NA], dtype=dtype)
    frame = DataFrame({"value": series, "other": ["a", "b"]})
    value = {"series": series, "frame": frame, "row": frame.iloc[1]}[owner]
    with pytest.raises(TypeError):
        value.to_numpy()
    with pytest.raises(TypeError):
        np.asarray(value)
    with pytest.raises(TypeError):
        series.to_numpy(dtype=dtype)
    exported = value.to_numpy(dtype="object")
    assert exported.dtype == np.dtype("object")
    assert exported.reshape(-1)[{"series": 1, "frame": 2, "row": 0}[owner]] is NA


@pytest.mark.parametrize("owner", ["series", "frame", "row"])
def test_native_filler_preserves_int64_precision(owner):
    series = series_of([BIG, NA], dtype="int64")
    frame = DataFrame({"value": series, "other": series_of([NA, BIG], dtype="int64")})
    value = {"series": series, "frame": frame, "row": frame.iloc[0]}[owner]
    expected = {"series": [BIG, -7], "frame": [[BIG, -7], [-7, BIG]], "row": [BIG, -7]}
    out = value.to_numpy(na_value=-7)
    assert out.dtype == np.dtype("int64")
    assert out.tolist() == expected[owner]


@pytest.mark.parametrize("owner", ["series", "frame", "row"])
def test_boolean_filler_and_explicit_float_are_distinct_exports(owner):
    series = series_of([True, NA], dtype="bool")
    frame = DataFrame({"x": series, "y": series_of([False, NA], dtype="bool")})
    value = {"series": series, "frame": frame, "row": frame.iloc[1]}[owner]
    filled = value.to_numpy(na_value=False)
    ordinary = value.to_numpy(dtype="float64")
    assert filled.dtype == np.dtype("bool")
    assert filled.shape == ordinary.shape
    assert np.isnan(ordinary.reshape(-1)[-1])
    assert not filled.reshape(-1)[-1]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_plain_numpy_merges_float_na_and_nan_without_widening(dtype):
    series = series_of(mixed_float(dtype))
    frame = DataFrame({"x": series, "y": series})
    for value in (series, frame, frame.iloc[0]):
        assert np.asarray(value).dtype == np.dtype(dtype)
    np.testing.assert_array_equal(series.to_numpy(), np.array([1.5, np.nan, np.nan], dtype=dtype))
    np.testing.assert_array_equal(series.to_numpy(na_value=-1), np.array([1.5, -1, np.nan], dtype=dtype))


def test_mixed_dense_frame_and_row_export_as_typed_objects():
    frame = DataFrame({"i": [BIG], "b": [True], "f": [float("nan")], "s": ["x"]})
    matrix = frame.to_numpy()
    row = np.asarray(frame.iloc[0])
    assert matrix.shape == (1, 4) and matrix.dtype == row.dtype == np.dtype("object")
    for cells in (matrix[0], row):
        assert type(cells[0]) is int and cells[0] == BIG
        assert cells[1] is True
        assert type(cells[2]) is float and math.isnan(cells[2])
        assert cells[3] == "x"


def test_explicit_numeric_conversion_and_filler_are_lossless():
    with pytest.raises(errors.PrecisionLossError):
        series_of([BIG]).to_numpy(dtype="float64")
    with pytest.raises(OverflowError):
        series_of([128]).to_numpy(dtype="int8")
    with pytest.raises(OverflowError):
        series_of([1, NA], dtype="int64").to_numpy(dtype="uint8", na_value=-1)
    with pytest.raises(errors.PrecisionLossError):
        series_of([1.5]).to_numpy(dtype="int64")
    np.testing.assert_array_equal(series_of([123]).to_numpy(dtype="U2"), np.array([123]).astype("U2"))
    as_text = series_of(["ab", NA], dtype="str").to_numpy(dtype="U", na_value="missing")
    assert as_text.tolist() == ["ab", "missing"]


def test_pandas_numpy_nullable_integer_promotion_reports_overflow():
    pytest.importorskip("pandas")
    series = series_of([BIG, NA], dtype="int64")
    frame = DataFrame({"x": series})
    for source in (series, frame):
        with pytest.raises(errors.PrecisionLossError):
            source.to_pandas(dtype_backend="numpy")


def test_fill_into_checks_every_column_and_filler_before_writing():
    frame = DataFrame({"x": mixed_float(), "y": [1, 2, BIG]})
    destination = np.full((3, 2), -123.0)[:, ::-1]
    expected = destination.copy()
    with pytest.raises(errors.PrecisionLossError):
        frame.fill_into(destination, na_value=0)
    np.testing.assert_array_equal(destination, expected)
    with pytest.raises(TypeError):
        frame.fill_into(destination[:, :1], columns=["x"], na_value=object())
    np.testing.assert_array_equal(destination, expected)
    frame.fill_into(destination[:, :1], columns=["x"], na_value=17)
    np.testing.assert_array_equal(destination[:, 0], [1.5, 17.0, np.nan])
    np.testing.assert_array_equal(destination[:, 1], expected[:, 1])


def test_float64_exports_round_to_narrower_float_targets():
    frame = DataFrame({"x": [0.1, 1.3, NA]})
    expected_f32 = np.array([[np.float32(0.1)], [np.float32(1.3)], [np.nan]], dtype=np.float32)
    expected_f16 = np.array([[np.float16(0.1)], [np.float16(1.3)], [np.nan]], dtype=np.float16)

    got_f32 = frame.to_numpy(dtype="float32")
    assert got_f32.dtype == np.dtype("float32")
    np.testing.assert_array_equal(got_f32, expected_f32)
    np.testing.assert_array_equal(np.asarray(frame, dtype="float32"), expected_f32)
    np.testing.assert_array_equal(frame["x"].to_numpy(dtype="float32"), expected_f32[:, 0])
    np.testing.assert_array_equal(frame.exec("x", dtype="float32"), expected_f32[:, 0])

    got_f16 = frame.to_numpy(dtype="float16")
    assert got_f16.dtype == np.dtype("float16")
    np.testing.assert_array_equal(got_f16, expected_f16)
    np.testing.assert_array_equal(frame["x"].to_numpy(dtype="float16"), expected_f16[:, 0])

    out = np.full((3, 1), -1.0, dtype=np.float32)
    frame.fill_into(out)
    assert out[0, 0] == np.float32(0.1)
    np.testing.assert_array_equal(out, expected_f32)

    # Exact integer endpoints succeed for float32; integers outside the float32
    # mantissa width raise PrecisionLossError on every export path.
    exact_f32 = DataFrame({"i": [2**24, NA]})
    out_exact = np.full((2, 1), -1.0, dtype=np.float32)
    exact_f32.fill_into(out_exact)
    np.testing.assert_array_equal(
        out_exact, np.array([[np.float32(2**24)], [np.nan]], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        exact_f32.to_numpy(dtype="float32"),
        np.array([[np.float32(2**24)], [np.nan]], dtype=np.float32),
    )

    inexact_f32 = DataFrame({"i": [2**24 + 1, NA]})
    out_i = np.full((2, 1), -1.0, dtype=np.float32)
    with pytest.raises(errors.PrecisionLossError, match="is not exactly representable as float32"):
        inexact_f32.fill_into(out_i)
    np.testing.assert_array_equal(out_i, [[-1.0], [-1.0]])
    for fn in (
        lambda: inexact_f32.to_numpy(dtype="float32"),
        lambda: inexact_f32["i"].to_numpy(dtype="float32"),
        lambda: inexact_f32.exec("i", dtype="float32"),
        lambda: inexact_f32["i"].astype("float32"),
    ):
        with pytest.raises(errors.PrecisionLossError) as ei:
            fn()
        assert isinstance(ei.value, ValueError)

    wide_bad = DataFrame({"i": [BIG]})
    out_bad = np.full((1, 1), -1.0, dtype=np.float32)
    with pytest.raises(errors.PrecisionLossError, match="is not exactly representable as float32"):
        wide_bad.fill_into(out_bad)
    np.testing.assert_array_equal(out_bad, [[-1.0]])


def test_integer_to_float_width_exactness_and_negative_zero_to_int():
    # float16: 2**11 succeeds, 2**11 + 1 raises PrecisionLossError, > 65504 raises OutOfBoundsError
    np.testing.assert_array_equal(
        DataFrame({"i": [2**11]}).to_numpy(dtype="float16"),
        np.array([[np.float16(2**11)]], dtype=np.float16),
    )
    with pytest.raises(errors.PrecisionLossError):
        DataFrame({"i": [2**11 + 1]}).to_numpy(dtype="float16")
    with pytest.raises(errors.OutOfBoundsError):
        DataFrame({"i": [70000]}).to_numpy(dtype="float16")

    # int32 -> float32 checks 24-bit exactness too
    s_i32 = DataFrame({"i": np.array([2**24 + 1], dtype=np.int32)})["i"]
    with pytest.raises(errors.PrecisionLossError):
        s_i32.to_numpy(dtype="float32")
    with pytest.raises(errors.PrecisionLossError):
        DataFrame({"i": [1, NA]}).to_numpy(dtype="float32", na_value=2**24 + 1)

    # cell write of inexact integer into float32 raises PrecisionLossError
    f32_col = DataFrame({"x": np.array([1.0], dtype=np.float32)})["x"]
    with pytest.raises(errors.PrecisionLossError):
        f32_col[0] = 2**24 + 1

    # float64 -> float32 of a float value keeps IEEE nearest rounding
    np.testing.assert_array_equal(
        DataFrame({"x": [0.1]}).to_numpy(dtype="float32"),
        np.array([[np.float32(0.1)]], dtype=np.float32),
    )

    # -0.0 -> integer converts to 0 on astype and export alike
    for target in ("int64", "int32"):
        assert DataFrame({"x": [-0.0]})["x"].astype(target).to_list() == [0]
        np.testing.assert_array_equal(
            DataFrame({"x": [-0.0]}).to_numpy(dtype=target),
            np.array([[0]], dtype=target),
        )
        np.testing.assert_array_equal(
            DataFrame({"x": [1, NA]}).to_numpy(dtype=target, na_value=-0.0),
            np.array([[1], [0]], dtype=target),
        )
    np.testing.assert_array_equal(
        DataFrame({"x": [-0.0]}).to_numpy(dtype="uint8"),
        np.array([[0]], dtype=np.uint8),
    )


def test_exec_uses_shared_numpy_admission_and_nan_policy():
    frame = DataFrame({"x": mixed_float()})
    with pytest.raises(TypeError):
        frame.exec("x > 0")
    np.testing.assert_array_equal(frame.exec("x > 0", na_value=False), [True, False, False])
    output = frame.exec("x", dtype="object")
    assert_cells(output)
    close = DataFrame({"close": [1.0, float("nan"), 3.0]})
    with pytest.raises(ValueError):
        close.exec("ema:2", nan_policy="raise")


def test_exec_rejects_options_conflicting_with_the_cached_directive():
    frame = DataFrame({"close": [1.0, 3.0, 5.0]})
    cached = frame["ma:2"].to_numpy()
    _, (before,) = frame.__reduce__()

    with pytest.raises(DirectiveValueError, match="different options"):
        frame.exec("MA:2", nan_policy="omit")

    np.testing.assert_array_equal(frame.exec("MA:2"), cached)
    np.testing.assert_array_equal(frame["ma:2"].to_numpy(), cached)
    _, (after,) = frame.__reduce__()
    assert after["version"] == before["version"] == 9
    assert after["continuation"] == before["continuation"]
    assert frame.columns == ["close", "ma:2"] and frame.is_computed("ma:2")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_masked_export_keeps_one_invalid_slot_and_its_shape(dtype):
    series = series_of(mixed_float(dtype))
    out = series.to_masked_array()
    assert out.dtype == np.dtype(dtype)
    assert out.mask.tolist() == [False, True, False]
    assert np.isnan(out.data[2])
    assert out.data[1] != 99
    frame = DataFrame({"x": series, "y": series_of([1, 2, NA], dtype="int64")})
    matrix = frame.to_masked_array()
    assert matrix.shape == (3, 2) and matrix.dtype == np.dtype("object")
    assert matrix.mask.tolist() == [[False, False], [True, False], [False, True]]
    assert math.isnan(matrix.data[2, 0])
    assert matrix.data[1, 0] is NA
    assert matrix.data.nbytes > 0 and matrix.mask.nbytes == 3 * 2


def test_masked_export_admits_data_and_mask_together(host_cap_library):
    from test.host_cap import run_capped

    rc, stdout, stderr, _, killed = run_capped("""
        import numpy as np, pyarrow as pa, pytest

        # Numeric float64 frame: data (8 bytes/row) + mask (1 byte/row) = 9 bytes/row.
        n8 = cap // 8 - 1
        arr = pa.array(np.arange(n8, dtype=np.float64), mask=np.arange(n8) % 7 == 3)
        f8 = volas.DataFrame.from_arrow(pa.table({"x": arr}), copy=False)
        with pytest.raises(MemoryError, match="physical memory"):
            f8.to_masked_array()
        n9 = cap // 9
        f9 = volas.DataFrame.from_arrow(pa.table({"x": arr.slice(0, n9)}), copy=False)
        out9 = f9.to_masked_array()
        assert out9.shape == (n9, 1) and out9.data.nbytes + out9.mask.nbytes == 9 * n9

        # Mixed frame (object dtype): pointers + mask (18 bytes/row) fit at cap // 20,
        # but boxed cells exceed cap and must be refused; a smaller frame succeeds.
        n_over = cap // 20
        mixed_over = volas.DataFrame.from_arrow(pa.table({
            "x": arr.slice(0, n_over),
            "y": pa.array(np.arange(n_over, dtype=np.int64), mask=np.arange(n_over) % 5 == 1),
        }), copy=False)
        with pytest.raises(MemoryError, match="physical memory"):
            mixed_over.to_masked_array()
        n_fit = cap // 256
        mixed_fit = volas.DataFrame.from_arrow(pa.table({
            "x": arr.slice(0, n_fit),
            "y": pa.array(np.arange(n_fit, dtype=np.int64), mask=np.arange(n_fit) % 5 == 1),
        }), copy=False)
        out_fit = mixed_fit.to_masked_array()
        assert out_fit.shape == (n_fit, 2) and out_fit.dtype == np.dtype("object")
    """, host_cap_library, pages=24)
    assert not killed and rc == 0, (rc, stdout, stderr)


def test_masked_export_never_leaks_invalid_integer_payload():
    series = series_of(np.ma.array(np.array([BIG, 777], dtype="int64"), mask=[False, True]))
    out = series.to_masked_array()
    assert out.dtype == np.dtype("int64")
    assert out.mask.tolist() == [False, True]
    assert out.data[0] == BIG and out.data[1] != 777


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_arrow_export_uses_only_native_na_as_null(dtype):
    pa = pytest.importorskip("pyarrow")
    series = series_of(mixed_float(dtype))
    array = series.to_arrow()
    assert array.type == {"float32": pa.float32(), "float64": pa.float64()}[dtype]
    assert array.is_null().to_pylist() == [False, True, False]
    assert math.isnan(array[2].as_py())
    table = DataFrame({"x": series}).to_arrow()
    assert table.column("x").is_null().to_pylist() == [False, True, False]
    assert_cells(Series.from_arrow(array).to_list())


@pytest.mark.parametrize("backend", ["numpy_nullable", "pyarrow"])
def test_pandas_backends_preserve_native_dtypes_and_validity(backend):
    pytest.importorskip("pandas")
    if backend == "pyarrow":
        pa = pytest.importorskip("pyarrow")
    frame = DataFrame({
        "narrow": series_of([1, NA, 2], dtype="int32"),
        "wide": series_of([BIG, NA, 0], dtype="int64"),
        "bool": series_of([True, NA, False], dtype="bool"),
        "text": series_of(["one", NA, "two"], dtype="str"),
        "f32": series_of(mixed_float("float32")),
        "f64": series_of(mixed_float("float64")),
        "stamp": np.array(["2024-01-01", "NaT", "2024-01-03"], dtype="datetime64[ns]"),
    })
    result = frame.to_pandas(dtype_backend=backend)
    if backend == "numpy_nullable":
        assert [str(result[key].dtype) for key in ("narrow", "wide", "bool", "f32", "f64")] == [
            "Int32", "Int64", "boolean", "Float32", "Float64",
        ]
        assert str(result["text"].dtype) == "string"
        assert str(result["stamp"].dtype) == "datetime64[ns, UTC]"
        assert frame.to_pandas().dtypes.equals(result.dtypes)
    else:
        assert [
            result[key].dtype.pyarrow_dtype for key in ("narrow", "wide", "bool", "text", "f32", "f64", "stamp")
        ] == [pa.int32(), pa.int64(), pa.bool_(), pa.large_string(), pa.float32(), pa.float64(), pa.timestamp("ns", tz="UTC")]
    assert int(result["wide"].iloc[0]) == BIG
    for name in ("f32", "f64"):
        assert result[name].isna().tolist() == [False, True, False]
        assert math.isnan(result[name].iloc[2])
        as_series = frame[name].to_pandas(dtype_backend=backend)
        assert as_series.dtype == result[name].dtype
        assert as_series.isna().tolist() == [False, True, False]
    restored = DataFrame.from_pandas(result)
    for name in ("f32", "f64"):
        assert restored[name].dtype == frame[name].dtype
        assert_cells(restored[name].to_list())
    assert restored["wide"].iloc[0] == BIG
    assert restored["narrow"].dtype == "int32"


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_pandas_numpy_merges_float_na_and_nan(dtype):
    pytest.importorskip("pandas")
    series = series_of(mixed_float(dtype))
    result = series.to_pandas(dtype_backend="numpy")
    assert result.dtype == np.dtype(dtype)
    assert result.isna().tolist() == [False, True, True]
    assert str(series.to_pandas().dtype) == {"float32": "Float32", "float64": "Float64"}[dtype]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_boxes_are_shared_for_na_and_builtin_for_nan(dtype):
    series = series_of(mixed_float(dtype))
    frame = DataFrame({"x": series})
    assert series.iloc[1] is NA
    assert type(series.iat[2]) is float and math.isnan(series.iat[2])
    assert_cells(series.to_list())
    assert_cells(list(series))
    assert_cells(list(series.to_dict().values()))
    assert_cells([frame.iloc[i].to_dict()["x"] for i in range(3)])
    assert frame.iloc[1]["x"] is NA
    assert_cells(series.to_numpy(dtype="object"))
    assert math.isnan(series.sum()) and type(series.sum()) is float
    assert series.iloc[1:2].sum() is NA
    with pytest.raises(TypeError):
        bool(NA)
    assert bool(series.iloc[2])


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        ("int64", [1, NA]),
        ("int32", [1, NA]),
        ("bool", [True, NA]),
        ("str", ["x", NA]),
        ("datetime64[ns]", np.array(["2024-01-01", "NaT"], dtype="datetime64[ns]")),
    ],
)
def test_native_na_box_is_identical_for_nonfloat_dtypes(dtype, values):
    series = series_of(values, dtype=dtype)
    frame = DataFrame({"x": series})
    assert series.iloc[1] is series.to_list()[1] is list(series)[1] is series.to_dict()[1] is NA
    assert frame.iloc[1]["x"] is frame.iloc[1].to_dict()["x"] is NA


def test_display_classifies_na_and_nan_before_formatting(tmp_path):
    series = series_of(mixed_float())
    frame = DataFrame({"x": series})
    for rendered in (repr(series), repr(frame), frame._repr_html_()):
        assert "NaN" in rendered
        assert "<NA>" in rendered or "&lt;NA&gt;" in rendered
    assert frame.to_csv(index=False).splitlines() == ["x", "1.5", '""', "NaN"]
    path = tmp_path / "values.csv"
    frame.to_csv(path, index=False)
    restored = read_csv(path)["x"]
    assert restored.isna().to_list() == [False, True, False]
    assert restored.isnan().to_list() == [False, False, True]
    assert frame.to_csv(index=False, na_rep="missing", float_format="%.1f").splitlines() == [
        "x", "1.5", "missing", "NaN",
    ]
    text = frame.to_string(na_rep="missing", float_format="%.1f")
    assert "missing" in text and "NaN" in text and "<NA>" not in text


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_dlpack_accepts_dense_nan_and_rejects_na(dtype):
    values = np.array([1.0, np.nan], dtype=dtype)
    dense = series_of(values)
    array = np.from_dlpack(dense)
    assert array.dtype == values.dtype
    assert np.isnan(array[1])
    with pytest.raises(BufferError):
        np.from_dlpack(series_of(mixed_float(dtype)))


@pytest.mark.parametrize(("dtype", "uint", "payload"), [
    ("float32", "uint32", 0x7FC01234),
    ("float64", "uint64", 0x7FF8000000001234),
])
def test_pickle_keeps_dtype_na_bitmap_and_valid_nan_payload(dtype, uint, payload):
    raw = np.array([1.5, 99.0, 0.0], dtype=dtype)
    raw.view(uint)[2] = payload
    series = series_of(np.ma.array(raw, mask=[False, True, False]), name="x")
    frame = DataFrame({"x": series})
    for value, get_series in ((series, lambda x: x), (frame, lambda x: x["x"])):
        restored = get_series(pickle.loads(pickle.dumps(value)))
        assert restored.name == "x" and restored.dtype == dtype
        assert_cells(restored.to_list())
        assert restored.to_masked_array().mask.tolist() == [False, True, False]
        assert int(restored.to_numpy().view(uint)[2]) == payload


def test_pickle_rejects_a_missing_or_malformed_current_na_bitmap():
    series = series_of(mixed_float())
    load, (record,) = series.__reduce__()
    dtype, payload, mask = record["column"]
    assert mask.tolist() == [False, True, False]
    for damaged in (
        (dtype, payload),
        (dtype, payload, np.zeros((1, 3), dtype=bool)),
        (dtype, payload, np.zeros(2, dtype=bool)),
        (dtype, payload, np.zeros(3, dtype=bool)),
    ):
        with pytest.raises((TypeError, ValueError)):
            load({**record, "column": damaged})
    for marker in ("format", "version"):
        with pytest.raises((TypeError, ValueError)):
            load({**record, marker: None})


def test_pickle_resumes_the_declared_nan_policy_and_clock():
    # Per-column recursive_clock mismatch restore checks are pinned in crates/volas-directive/tests/restore_invariants_na_payload.rs.
    frame = DataFrame(
        {"close": [1.0, 3.0, float("nan"), NA, 7.0]},
        index=np.arange(5),
        window=32,
        max_lookback=["ema:2"],
        nan_policy="omit",
        ignore_na=False,
    )
    before = frame["ema:2"].to_masked_array()
    load, (record,) = frame.__reduce__()
    assert record["version"] == 9 and isinstance(record["continuation"], bytes)
    cont = record["continuation"]
    for bad_cont in (cont[:-1], cont + b"\x00", cont[:-1] + bytes([cont[-1] ^ 0x01])):
        with pytest.raises(ValueError, match="invalid volas pickle: malformed live continuation record"):
            load({**record, "continuation": bad_cont})
    resumed = pickle.loads(pickle.dumps(frame))
    for owner in (frame, resumed):
        owner.append(DataFrame({"close": [9.0, NA, 11.0]}, index=np.arange(5, 8)))
    full = frame["ema:2"].to_masked_array()
    restored = resumed["ema:2"].to_masked_array()
    np.testing.assert_array_equal(restored.mask, full.mask)
    np.testing.assert_array_equal(restored.data.view("uint64"), full.data.view("uint64"))
    np.testing.assert_array_equal(full.mask[:len(before)], before.mask)


def test_copy_keeps_na_and_nan_independent_of_later_writes():
    frame = DataFrame({"x": mixed_float()})
    row = frame.iloc[1]
    cloned = frame.copy()
    deep = copy.deepcopy(frame)
    restored_row = pickle.loads(pickle.dumps(row))
    frame.iat[1, 0] = 5.0
    frame.iat[2, 0] = NA
    assert restored_row["x"] is row["x"] is NA
    assert_cells(cloned["x"].to_list())
    assert_cells(deep["x"].to_list())
    assert frame.iat[1, 0] == 5.0 and frame.iat[2, 0] is NA


def test_pickle_keeps_cached_boolean_values_and_missing_truths():
    frame = DataFrame({"x": mixed_float()})
    assert frame["x > 0"].to_list() == [True, NA, False]
    restored = pickle.loads(pickle.dumps(frame))
    series = restored["x > 0"]
    assert restored.is_computed("x > 0")
    assert series.dtype == "bool"
    assert series.iloc[1] is NA
    assert series.to_numpy(na_value=False).tolist() == [True, False, False]


def test_pickle_keeps_time_aggregation_options():
    stamps = np.array(
        ["2024-01-01T00:00", "2024-01-01T00:01", "2024-01-01T00:05"],
        dtype="datetime64[ns]",
    )
    frame = DataFrame({"volume": [1.0, float("nan"), 3.0]}, index=stamps)
    bars = frame.cumulate("5m", {"volume": "sum"}, nan_policy="omit", min_count=2)
    _, (record,) = bars.__reduce__()
    assert record["version"] == 9 and isinstance(record["continuation"], bytes)
    restored = pickle.loads(pickle.dumps(bars))
    assert restored["volume"].na_count() == bars["volume"].na_count()
    assert restored["volume"].iloc[0] is NA
    assert restored.cumulate("5m", {"volume": "sum"}, nan_policy="omit", min_count=2).equals(restored)
    with pytest.raises(ValueError, match="different cumulators"):
        restored.cumulate("5m", {"volume": "sum"}, nan_policy="omit", min_count=1)
    restored.append(DataFrame({"volume": [float("nan")]}, index=np.array(["2024-01-01T00:06"], dtype="datetime64[ns]")))
    assert restored["volume"].iloc[1] is NA
    restored.append(DataFrame({"volume": [4.0]}, index=np.array(["2024-01-01T00:07"], dtype="datetime64[ns]")))
    assert restored["volume"].iloc[1] == 7.0


def test_pickle_rejects_mismatched_aggregate_dtype_atomically():
    stamps = np.array(
        ["2024-01-01T00:00", "2024-01-01T00:05"], dtype="datetime64[ns]",
    )
    raw = DataFrame({"volume": [1.5, 2.5]}, index=stamps)
    bars = raw.cumulate("5m", {"volume": "count"})
    load, (record,) = bars.__reduce__()
    assert record["version"] == 9 and isinstance(record["continuation"], bytes)
    (name, (dtype, counts, mask)), = record["columns"]
    assert name == "volume" and dtype == "int64"

    corrupt = {**record, "columns": [(name, ("float64", counts.astype("float64"), mask))]}
    with pytest.raises(ValueError, match='live continuation does not match the data for column "volume"'):
        load(corrupt)

    restored = load(record)
    assert bars["volume"].dtype == restored["volume"].dtype == "int64"
    assert bars["volume"].to_list() == restored["volume"].to_list() == [1, 1]


def empty_count_frame():
    raw = DataFrame(
        {"volume": np.array([], dtype="float32"), "trades": np.array([], dtype="int32")},
        index=np.array([], dtype="datetime64[ns]"),
    )
    return raw.cumulate("5m", {"volume": "count", "trades": "count"})


def test_pickle_keeps_the_ordered_raw_schema_of_an_empty_time_frame():
    bars = empty_count_frame()
    restored = pickle.loads(pickle.dumps(bars))
    stamp = np.array(["2024-01-01T00:01"], dtype="datetime64[ns]")
    wide = DataFrame({"volume": [2.0**128]}, index=stamp)
    fine = DataFrame(
        {"volume": np.array([1.25], dtype="float32"), "trades": np.array([2], dtype="int32")},
        index=stamp,
    )
    wide_int = DataFrame({"trades": [2**40]}, index=stamp)
    for frame in (bars, restored):
        _, (record,) = frame.__reduce__()
        assert record["version"] == 9 and isinstance(record["continuation"], bytes)
        assert frame["volume"].dtype == frame["trades"].dtype == "int64"
        with pytest.raises(OverflowError, match="float32"):
            frame.append(wide)
        with pytest.raises(OverflowError, match="int32"):
            frame.append(wide_int)
        assert frame.shape == (0, 2)

        frame.append(fine)
        assert frame["volume"].dtype == frame["trades"].dtype == "int64"
        assert frame["volume"].to_list() == frame["trades"].to_list() == [1]
        after_restore = pickle.loads(pickle.dumps(frame))
        assert after_restore["volume"].to_list() == after_restore["trades"].to_list() == [1]


def test_pickle_rejects_empty_time_frame_without_continuation():
    # Empty time-frame raw_schema absence check is pinned in crates/volas-time/tests/forming_bar_restore_invariants.rs.
    load, (record,) = empty_count_frame().__reduce__()
    assert record["version"] == 9 and isinstance(record["continuation"], bytes)
    without = {k: v for k, v in record.items() if k != "continuation"}
    with pytest.raises(ValueError, match="invalid record fields"):
        load(without)
    with pytest.raises(ValueError, match='no "continuation" entry'):
        load({**without, "raw_schema": []})
    with pytest.raises(ValueError, match="invalid volas pickle: unsupported live continuation format"):
        load({**record, "continuation": b""})


@pytest.mark.parametrize(("case", "mutate", "pattern"), [
    (
        "reordered",
        lambda cols: [cols[1], cols[0]],
        r'live continuation does not match the data for column "trades"',
    ),
    (
        "unknown_dtype",
        lambda cols: [("volume", ("unknown", cols[0][1][1], cols[0][1][2])), cols[1]],
        r"unknown column dtype",
    ),
])
def test_pickle_rejects_mismatched_empty_time_frame_columns(case, mutate, pattern):
    # Empty time-frame invalid raw_schema checks are pinned in crates/volas-time/tests/forming_bar_restore_invariants.rs.
    load, (record,) = empty_count_frame().__reduce__()
    assert record["version"] == 9 and isinstance(record["continuation"], bytes)
    with pytest.raises(ValueError, match=pattern):
        load({**record, "columns": mutate(record["columns"])})


def assert_pickle_series_bits(actual, expected):
    assert actual.dtype == expected.dtype
    assert list(actual.index) == list(expected.index)
    actual = actual.to_masked_array()
    expected = expected.to_masked_array()
    np.testing.assert_array_equal(actual.mask, expected.mask)
    assert actual.data.tobytes() == expected.data.tobytes()


@pytest.mark.parametrize("directive", ["ema:4", "ema:4@(1)"])
def test_pickle_raw_warmup_keeps_native_columns_and_resumes(directive):
    close = series_of([1.0, NA, 3.0, 4.0, 5.0], dtype="float32")
    frame = DataFrame({"close": close})
    frame[directive]
    start = 2
    sliced = frame.iloc[start:]
    load, (record,) = sliced.__reduce__()
    assert record["version"] == 9 and isinstance(record["continuation"], bytes)
    restored = pickle.loads(pickle.dumps(sliced))
    _, (saved,) = restored.__reduce__()
    assert saved["continuation"] == record["continuation"]
    (col_name, (dtype, values, mask)), *others = record["columns"]
    assert col_name == "close" and dtype == "float32" and values.dtype == np.dtype(dtype)
    for bad_payload in (
        ("float64", values.astype("float64"), mask),
        (dtype, values, np.zeros(len(values) - 1, dtype=bool)),
        (dtype, values, np.zeros(len(values), dtype=bool)),
    ):
        with pytest.raises(ValueError):
            load({**record, "columns": [("close", bad_payload), *others]})

    suffix = DataFrame({"close": series_of([6.0, NA, 8.0], dtype="float32")})
    for owner in (frame, restored):
        owner.append(suffix)
    assert_pickle_series_bits(restored[directive], frame[directive].iloc[start:])


@pytest.mark.parametrize("last", [5.0, float("nan")], ids=["seeded", "poison"])
def test_pickle_bound_endpoints_preserve_words_and_continue_after_same_label_write(last):
    frame = DataFrame({"close": [1.0, 2.0, 3.0, NA, last]}, index=np.arange(5))
    last_ema = frame["ema:3"].iat[-1]
    if math.isnan(last):
        assert math.isnan(last_ema)
    else:
        assert last_ema == 3.5
    _, (record,) = frame.__reduce__()
    assert (record["format"], record["version"]) == ("volas", 9)
    assert isinstance(record["continuation"], bytes)

    restored = pickle.loads(pickle.dumps(frame))
    sliced = pickle.loads(pickle.dumps(frame.iloc[4:]))
    _, (again,) = restored.__reduce__()
    assert again["continuation"] == record["continuation"]
    assert_pickle_series_bits(sliced["ema:3"], frame["ema:3"].iloc[4:])
    assert_pickle_series_bits(restored["ema:3"], frame["ema:3"])

    for labels, values in (([5], [7.0]), ([5], [6.0]), ([6, 7], [NA, 9.0])):
        for owner in (frame, restored, sliced):
            owner.append(DataFrame({"close": values}, index=labels, dtype="float64"))
        assert_pickle_series_bits(restored["ema:3"], frame["ema:3"])
        assert_pickle_series_bits(sliced["ema:3"], frame["ema:3"].iloc[4:])


def test_pickle_ring_words_are_bit_exact_in_strided_and_swapped_arrays():
    directive = "ma:40"
    values = np.arange(1.0, 57.0)
    nan_bits = 0x7FF800000000ABCD
    values.view("uint64")[45] = nan_bits
    missing = np.zeros(len(values), dtype=bool)
    missing[26] = True
    frame = DataFrame(
        {"close": np.ma.array(values, mask=missing)},
        index=np.arange(len(values)), window=80, max_lookback=[directive], window_basis="rows",
    )
    frame[directive]
    load, (record,) = frame.__reduce__()
    assert record["version"] == 9 and isinstance(record["continuation"], bytes)
    rebuilt = []
    for name, (dtype, col_values, mask) in record["columns"]:
        if dtype == "float64":
            backing = np.empty(col_values.size * 2, dtype=col_values.dtype.newbyteorder("S"))
            strided = backing[::2]
            strided.view(np.dtype("uint64").newbyteorder("S"))[:] = col_values.view("uint64")
            col_values = strided
        rebuilt.append((name, (dtype, col_values, mask)))

    restored = load({**record, "columns": rebuilt})
    _, (again,) = restored.__reduce__()
    assert again["continuation"] == record["continuation"]
    assert_pickle_series_bits(restored[directive], frame[directive])

    suffix = DataFrame({"close": np.arange(57.0, 103.0)}, index=np.arange(56, 102))
    for owner in (frame, restored):
        owner.append(suffix)
    assert_pickle_series_bits(restored[directive], frame[directive])
    assert not math.isnan(restored[directive].iat[-1])


def test_pickle_rejects_invalid_source_binding_and_words_without_publishing():
    directive = "ema:3"
    frame = DataFrame({"close": [1.0, 2.0, 3.0, 4.0, 5.0]})
    baseline = frame[directive].to_list()
    load, (record,) = frame.__reduce__()
    assert (record["format"], record["version"]) == ("volas", 9)
    assert isinstance(record["continuation"], bytes)

    (name, (_, close, mask)), *others = record["columns"]
    replacements = [
        {"version": 7},
        {"version": 8},
        {"format": "unknown"},
        {"continuation": b""},
        {"continuation": b"BADMAGIC"},
        {"continuation": record["continuation"][:-1]},
        {"continuation": record["continuation"] + b"\x00"},
        {"columns": [(name, ("float32", close.astype("float32"), mask)), *others]},
    ]
    for replacement in replacements:
        with pytest.raises(ValueError):
            load({**record, **replacement})
    without_continuation = dict(record)
    del without_continuation["continuation"]
    with pytest.raises(ValueError):
        load(without_continuation)

    assert frame[directive].to_list() == baseline
    assert load(record)[directive].to_list() == baseline

    changed_schema = frame.copy()
    changed_schema["close"] = close.astype("float32")
    restored_stale = pickle.loads(pickle.dumps(changed_schema))
    for candidate in (changed_schema, restored_stale):
        with pytest.raises(ValueError, match="after a column write"):
            candidate.to_numpy()
    restored_stale.fulfill()
    np.testing.assert_array_equal(restored_stale[directive].to_numpy(), restored_stale.exec(directive))


@pytest.mark.parametrize("channel", ["values", "mask"])
def test_pickle_rejects_mutated_column_payload_and_disallows_list_callbacks(channel):
    # Internal continuation words late-preflight check is pinned in crates/volas-directive/tests/restore_invariants_na_payload.rs.
    directive = "ema:3"
    frame = DataFrame({"close": [1.0, NA, 3.0, 4.0]}, window=12, max_lookback=[directive])
    expected = frame[directive].to_list()
    load, (record,) = frame.__reduce__()
    assert record["version"] == 9 and isinstance(record["continuation"], bytes)
    (name, (dtype, values, mask)), *others = record["columns"]
    vals_copy = values.copy()
    mask_copy = mask.copy()

    # Exact-list admission blocks Python callback subclasses from mutating column buffers mid-unpickle.
    class ChangePayload(list):
        def __iter__(self):
            if channel == "values":
                vals_copy.fill(np.nan)
            else:
                mask_copy.fill(False)
            return super().__iter__()

    with pytest.raises(TypeError, match=re.escape("invalid volas pickle: columns must be a list")):
        load({**record, "columns": ChangePayload([(name, (dtype, vals_copy, mask_copy)), *others])})

    # Direct mutation of the mutable column array or mask is rejected against the v9 shell/continuation.
    if channel == "values":
        vals_copy[0] = np.nan
        pattern = r'live continuation does not match the data for column "close"'
    else:
        mask_copy.fill(False)
        pattern = r"a dense column must omit its NA bitmap"
    with pytest.raises(ValueError, match=pattern):
        load({**record, "columns": [(name, (dtype, vals_copy, mask_copy)), *others]})

    # Restored frame is independent of post-unpickle mutations to the caller's input arrays.
    live_vals = values.copy()
    live_mask = mask.copy()
    restored = load({**record, "columns": [(name, (dtype, live_vals, live_mask)), *others]})
    live_vals.fill(999.0)
    live_mask.fill(True)
    assert restored[directive].to_list() == frame[directive].to_list() == expected
